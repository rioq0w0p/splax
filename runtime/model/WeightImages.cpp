// Modified in this Apache-2.0 fork of incoai/splash (base v1.8.1).
#include "model/WeightImages.hpp"

#include "model/Bfloat16.hpp"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace splash::model {

namespace {

bool fastRestoreEnabled() noexcept {
  const char *env = std::getenv("SPLASH_FAST_RESTORE");
  if (!env) return false;
  const std::string_view sv(env);
  return sv == "1" || sv == "true" || sv == "on";
}

uint64_t fnv1a64(std::string_view s) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : s) {
    h ^= static_cast<uint64_t>(c);
    h *= 1099511628211ULL;
  }
  return h;
}

std::string hex64(uint64_t v) {
  std::ostringstream oss;
  oss << std::hex << std::setfill('0') << std::setw(16) << v;
  return oss.str();
}

std::filesystem::path fastRestoreCachePath(const std::string &contentIdentity,
                                           const std::string &component,
                                           uint64_t bytes) {
  if (contentIdentity.empty()) return {};
  std::filesystem::path base;
  if (const char *dir = std::getenv("SPLASH_WEIGHT_CACHE_DIR"); dir && *dir) {
    base = dir;
  } else if (const char *home = std::getenv("HOME"); home && *home) {
    base = std::filesystem::path(home) / "Library/Caches/Splash/weight-cache";
  } else {
    return {};
  }
  const std::string dirName = hex64(fnv1a64(contentIdentity));
  const std::string key = contentIdentity + "|" + component + "|" + std::to_string(bytes);
  return base / dirName / (hex64(fnv1a64(key)) + ".wimg");
}

bool cacheFileReady(const std::filesystem::path &path, uint64_t expectedBytes) noexcept {
  if (path.empty() || !expectedBytes) return false;
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && static_cast<uint64_t>(st.st_size) == expectedBytes;
}

struct CachedImageJob {
  std::filesystem::path path;
  std::span<uint8_t> dst;
};

bool readSingleFileNocache(const std::filesystem::path &path, std::span<uint8_t> dst) noexcept {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  ::fcntl(fd, F_NOCACHE, 1);
  constexpr uint64_t kChunk = 16ULL << 20;
  const uint64_t total = dst.size();
  const size_t nChunks = static_cast<size_t>((total + kChunk - 1) / kChunk);
  std::atomic<bool> ok{true};
  if (nChunks <= 1) {
    uint64_t off = 0;
    while (off < total) {
      const ssize_t r = ::pread(fd, dst.data() + off, static_cast<size_t>(total - off), static_cast<off_t>(off));
      if (r <= 0) { ok.store(false, std::memory_order_relaxed); break; }
      off += static_cast<uint64_t>(r);
    }
  } else {
    parallelFor(nChunks, [&](size_t idx, unsigned) {
      if (!ok.load(std::memory_order_relaxed)) return;
      const uint64_t start = static_cast<uint64_t>(idx) * kChunk;
      const uint64_t len = std::min(kChunk, total - start);
      uint64_t off = 0;
      while (off < len) {
        const ssize_t r = ::pread(fd, dst.data() + start + off, static_cast<size_t>(len - off),
                                  static_cast<off_t>(start + off));
        if (r <= 0) { ok.store(false, std::memory_order_relaxed); return; }
        off += static_cast<uint64_t>(r);
      }
    });
  }
  ::close(fd);
  return ok.load(std::memory_order_relaxed);
}

bool readBatchNocache(const std::vector<CachedImageJob> &jobs) noexcept {
  if (jobs.empty()) return true;
  std::atomic<bool> ok{true};
  parallelFor(jobs.size(), [&](size_t idx, unsigned) {
    if (!ok.load(std::memory_order_relaxed)) return;
    const auto &job = jobs[idx];
    const int fd = ::open(job.path.c_str(), O_RDONLY);
    if (fd < 0) { ok.store(false, std::memory_order_relaxed); return; }
    ::fcntl(fd, F_NOCACHE, 1);
    uint64_t off = 0;
    while (off < job.dst.size()) {
      const size_t chunk = static_cast<size_t>(std::min<uint64_t>(job.dst.size() - off, 16ULL << 20));
      const ssize_t r = ::pread(fd, job.dst.data() + off, chunk, static_cast<off_t>(off));
      if (r <= 0) { ok.store(false, std::memory_order_relaxed); break; }
      off += static_cast<uint64_t>(r);
    }
    ::close(fd);
  });
  return ok.load(std::memory_order_relaxed);
}

void saveWeightCacheAtomic(const std::filesystem::path &path, std::span<const uint8_t> data) noexcept {
  if (path.empty() || data.empty()) return;
  try {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) return;
    const std::filesystem::path tmp = path.string() + ".tmp." + std::to_string(::getpid());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return;
    ::fcntl(fd, F_NOCACHE, 1);
    size_t off = 0;
    bool ok = true;
    while (off < data.size()) {
      const size_t chunk = std::min<size_t>(data.size() - off, 16u << 20);
      const ssize_t w = ::write(fd, data.data() + off, chunk);
      if (w <= 0) { ok = false; break; }
      off += static_cast<size_t>(w);
    }
    if (::close(fd) != 0) ok = false;
    if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
      ::unlink(tmp.c_str());
    }
  } catch (...) {
  }
}

} // namespace

WeightFile WeightImages::load(ImagePlan image) {
  // A restore's writer holds its image in place (restore()).
  if (released_ && restored_) throw std::logic_error("weights load while a restore is under way");
  const bool useFast = fastRestoreEnabled();
  const std::filesystem::path cachePath =
      useFast ? fastRestoreCachePath(contentIdentity_, image.component, image.bytes) : std::filesystem::path{};
  metal::MetalBuffer buffer =
      released_ ? backend_->reserveBuffer(image.bytes, metal::BufferStorage::Shared, image.component)
                : backend_->allocateBuffer(image.bytes, metal::BufferStorage::Shared, image.component);
  if (!released_) {
    const bool hit = useFast && cacheFileReady(cachePath, image.bytes) &&
                     readSingleFileNocache(cachePath, contentsOf(buffer));
    if (!hit) {
      image.write(contentsOf(buffer), buffer);
      if (useFast && !cachePath.empty()) {
        saveWeightCacheAtomic(cachePath, contentsOf(buffer));
      }
    }
  }
  WeightFile file(*backend_, buffer, image.component, image.magic, image.layer, image.type,
                  image.declaredBytes ? image.declaredBytes : buffer.sizeBytes(), contentIdentity_,
                  std::move(image.planned), std::move(image.formats));
  images_.push_back({std::move(image.component), std::move(buffer), std::move(image.write), cachePath});
  return file;
}

WeightImages::~WeightImages() { static_cast<void>(endWrite()); }

std::exception_ptr WeightImages::endWrite() {
  if (!writing_) return nullptr;
  writing_->thread.join();
  const std::exception_ptr failure = writing_->failure;
  writing_.reset();
  return failure;
}

void WeightImages::release() {
  // The next restore writes the image again, so its write's failure, if
  // any, no longer matters.
  static_cast<void>(endWrite());
  // During a restore, only the images it took back hold memory.
  const size_t held = released_ ? restored_ : images_.size();
  backend_->beginResidencyBatch();
  for (size_t index = 0; index < held; ++index) backend_->releaseMemory(images_[index].buffer);
  backend_->endResidencyBatch(false);
  released_ = true;
  restored_ = 0;
}

bool WeightImages::writing() const noexcept {
  return writing_ && !writing_->ended.load(std::memory_order_acquire);
}

bool WeightImages::restore(const metal::AllocationAdmission &admit) {
  if (!released_) throw std::logic_error("weights are not released");
  if (writing()) throw std::logic_error("weights restored while an image is being written");
  if (const std::exception_ptr failure = endWrite()) {
    try {
      std::rethrow_exception(failure);
    } catch (const metal::MetalAllocationError &) {
      // A writer refused memory of its own leaves the image released too.
      backend_->releaseMemory(images_[--restored_].buffer);
      throw;
    }
  }
  const bool useFast = fastRestoreEnabled();
  if (useFast && restored_ < images_.size() &&
      cacheFileReady(images_[restored_].cachePath, images_[restored_].buffer.sizeBytes())) {
    const size_t startIdx = restored_;
    std::vector<CachedImageJob> jobs;
    backend_->beginResidencyBatch();
    try {
      while (restored_ < images_.size()) {
        Image &image = images_[restored_];
        if (!cacheFileReady(image.cachePath, image.buffer.sizeBytes())) break;
        const metal::AllocationResult admitted =
            admit(image.buffer.sizeBytes(), [&] { backend_->restoreMemory(image.buffer); });
        if (!admitted) {
          if (restored_ == startIdx) {
            backend_->endResidencyBatch(false);
            throw metal::MetalAllocationError("unable to restore " + image.component + ": " +
                                                  metal::allocationFailureName(admitted.failure),
                                              admitted.failure);
          }
          break;
        }
        jobs.push_back({image.cachePath, contentsOf(image.buffer)});
        ++restored_;
      }
    } catch (...) {
      backend_->endResidencyBatch(false);
      throw;
    }
    backend_->endResidencyBatch(!jobs.empty());
    if (!jobs.empty()) {
      auto writing = std::make_unique<Writing>();
      writing->thread = std::thread([jobs = std::move(jobs), this, startIdx, count = restored_ - startIdx,
                                     &state = *writing, written = written_] {
        try {
          if (!readBatchNocache(jobs)) {
            for (size_t i = 0; i < count; ++i) {
              Image &img = images_[startIdx + i];
              img.write(contentsOf(img.buffer), img.buffer);
            }
          }
        } catch (...) {
          state.failure = std::current_exception();
        }
        state.ended.store(true, std::memory_order_release);
        if (written) written();
      });
      writing_ = std::move(writing);
    }
  } else if (restored_ < images_.size()) {
    Image &image = images_[restored_];
    const metal::AllocationResult admitted =
        admit(image.buffer.sizeBytes(), [&] { backend_->restoreMemory(image.buffer); });
    if (!admitted)
      throw metal::MetalAllocationError("unable to restore " + image.component + ": " +
                                            metal::allocationFailureName(admitted.failure),
                                        admitted.failure);
    ++restored_;
    auto writing = std::make_unique<Writing>();
    writing->thread = std::thread([&image, &state = *writing, written = written_, useFast] {
      try {
        image.write(contentsOf(image.buffer), image.buffer);
        if (useFast && !image.cachePath.empty()) {
          saveWeightCacheAtomic(image.cachePath, contentsOf(image.buffer));
        }
      } catch (...) {
        state.failure = std::current_exception();
      }
      state.ended.store(true, std::memory_order_release);
      if (written) written();
    });
    writing_ = std::move(writing);
  }
  released_ = restored_ < images_.size() || writing_ != nullptr;
  return !released_;
}

std::vector<WeightImages::Contents> WeightImages::contents() const {
  std::vector<Contents> result;
  for (const Image &image : images_) {
    const auto *bytes = static_cast<const uint8_t *>(image.buffer.contents());
    result.push_back({image.component, {bytes, bytes ? image.buffer.sizeBytes() : 0}});
  }
  return result;
}

unsigned loadThreads() noexcept { return std::max(1u, std::thread::hardware_concurrency()); }

void parallelFor(size_t count, const std::function<void(size_t index, unsigned thread)> &task) {
  struct Work {
    Work(const std::function<void(size_t, unsigned)> &task, size_t count) : task(task), count(count) {}
    const std::function<void(size_t, unsigned)> &task;
    const size_t count;
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex failureMutex;
    std::exception_ptr failure;
  } work(task, count);
  // Each worker takes indices until none is left; libdispatch runs the
  // workers on its own threads.
  dispatch_apply_f(std::min<size_t>(count, loadThreads()), DISPATCH_APPLY_AUTO, &work, [](void *context, size_t thread) {
    auto &work = *static_cast<Work *>(context);
    for (size_t index; !work.failed.load(std::memory_order_relaxed) && (index = work.next++) < work.count;) {
      try {
        work.task(index, static_cast<unsigned>(thread));
      } catch (...) {
        std::lock_guard lock(work.failureMutex);
        if (!work.failure) work.failure = std::current_exception();
        work.failed = true;
      }
    }
  });
  if (work.failure) std::rethrow_exception(work.failure);
}

void writeGdnDecay(const uint8_t *values, uint64_t count, bool bfloat16, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    float logarithm;
    if (bfloat16) {
      uint16_t bits;
      std::memcpy(&bits, values + 2 * i, 2);
      logarithm = widenBfloat16(bits);
    } else {
      std::memcpy(&logarithm, values + 4 * i, 4);
    }
    const auto decay = static_cast<float>(-std::exp(static_cast<double>(logarithm)));
    if (!std::isfinite(decay)) throw std::runtime_error("non-finite GDN decay");
    std::memcpy(to + 4 * i, &decay, 4);
  }
}

void zeroUnwritten(std::span<uint8_t> image, std::vector<std::pair<uint64_t, uint64_t>> extents) {
  std::sort(extents.begin(), extents.end());
  uint64_t written = 0;
  for (const auto &[offset, bytes] : extents) {
    if (offset > image.size() || bytes > image.size() - offset)
      throw std::out_of_range("weight image extent is out of bounds");
    if (offset > written) std::memset(image.data() + written, 0, offset - written);
    written = std::max(written, offset + bytes);
  }
  std::memset(image.data() + written, 0, image.size() - written);
}

} // namespace splash::model
