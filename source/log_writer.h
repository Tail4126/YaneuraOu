#ifndef LOG_WRITER_H_INCLUDED
#define LOG_WRITER_H_INCLUDED

// ---------------------------------------------------------------------------
//  学習用ログ (movepick_log.h の MOVE_ORDER_LOG と、lmr_log.h の LMR_LOG) で共通の部分
//  (パッチ YaneuraOu-masterX-extra で追加したファイル。どちらかを define したときだけ使う)
//
//    env_*()   : 環境変数の設定を読む
//    uniform01(): 抽選用の乱数 (スレッドごと)
//    Pause     : 生きている間、このスレッドの抽選を止める
//    Writer    : スレッドごとに1ファイルへ書き出す
// ---------------------------------------------------------------------------

#if defined(MOVE_ORDER_LOG) || defined(LMR_LOG)

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>  // _getpid()
#else
#include <unistd.h>   // getpid()
#endif

#include "misc.h"

namespace YaneuraOu {
namespace BinLog {

// 💡 設定はプログラムの起動時 (main() より前) に、名前空間スコープの変数へ1回だけ読むこと。
//     関数内のstatic変数にすると、探索スレッドが初めて呼び出したときに初期化される。
//     -fno-threadsafe-statics でbuildすると (MakefileのWindows + clang++向けの設定) この初期化は排他されないので、
//     複数のスレッドが同時に初めて呼び出すと、同じ変数を同時に初期化してしまうことがある。
inline std::string env_string(const char* name, const char* def) {
    const char* v = std::getenv(name);
    return v ? v : def;
}
inline double env_double(const char* name, double def) {
    const char* v = std::getenv(name);
    return v ? std::atof(v) : def;
}
inline int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    return v ? std::atoi(v) : def;
}

// スレッドごとの xorshift64
inline uint64_t rand64() {
    thread_local uint64_t s = 0;
    if (s == 0)
        s = (uint64_t(std::chrono::steady_clock::now().time_since_epoch().count())
             ^ uint64_t(uintptr_t(&s)))
          | 1;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

inline double uniform01() { return double(rand64() >> 11) * (1.0 / 9007199254740992.0); }

// このスレッドの抽選を止めている数。0でなければ、どのログも記録しない。
inline int& paused() {
    thread_local int n = 0;
    return n;
}

// ログを取るためだけに追加で行う探索 (LMR_LOG_ORACLE) の間、抽選を止める。
// 通常の探索には無い局面の判断が、ログに混ざらないようにするため。
struct Pause {
    Pause() { ++paused(); }
    ~Pause() { --paused(); }
    Pause(const Pause&)            = delete;
    Pause& operator=(const Pause&) = delete;
};

// ログファイル名の通し番号
inline std::atomic<int> g_file_id{0};

// スレッドごとに1ファイル。(thread_local変数として持つ)
//  ファイルを開けないときや、途中で書けなくなったとき (ディスクが一杯など) は、info string で1回だけ知らせて、
//  そのスレッドの記録をやめる。書けなかったところから先は何も書かないので、途中のレコードがずれることはない。
//  (末尾のレコードが途中で切れることはある。読む側のスクリプトは、欠けた末尾を捨てる)
class Writer {
   public:
    // prefix : ファイル名の先頭 , header : ファイルの先頭に書くもの (なければ空)
    Writer(const char* prefix_, std::string dir_, std::string header_ = "") :
        prefix(prefix_), dir(std::move(dir_)), header(std::move(header_)) {}
    ~Writer() {
        flush();
        if (fp)
            std::fclose(fp);
    }
    Writer(const Writer&)            = delete;
    Writer& operator=(const Writer&) = delete;

    void write(const void* data, size_t size) {
        if (stopped || (!fp && !open()))
            return;
        const char* p = static_cast<const char*>(data);
        buffer.insert(buffer.end(), p, p + size);
    }

    // 1ノード (1レコード) を書き終えるたびに呼び出す。
    void end_record() {
        if (++count % 256 == 0 || buffer.size() >= (1 << 20))
            flush();
    }

   private:
    bool open() {
        const long long t = (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::system_clock::now().time_since_epoch())
                              .count();
        // 💡 同じディレクトリに複数のエンジン(プロセス)が同時に書き出しても名前が重ならないように、
        //     プロセスIDも入れる。
#if defined(_WIN32)
        const long long pid = (long long) _getpid();
#else
        const long long pid = (long long) getpid();
#endif
        path = dir + "/" + prefix + "_" + std::to_string(t) + "_" + std::to_string(pid) + "_"
             + std::to_string(g_file_id++) + ".bin";
        fp = std::fopen(path.c_str(), "wb");
        if (!fp)
        {
            stop("cannot open");
            return false;
        }
        // 自前のbufferから書くので、stdioのbufferは使わない。(書けなかったことが、その場でわかる)
        std::setvbuf(fp, nullptr, _IONBF, 0);
        buffer.assign(header.begin(), header.end());
        return true;
    }

    void flush() {
        if (!fp || buffer.empty())
            return;
        const size_t written = std::fwrite(buffer.data(), 1, buffer.size(), fp);
        if (written != buffer.size())
            stop("cannot write to");
        buffer.clear();
    }

    void stop(const char* what) {
        stopped = true;
        sync_cout << "info string Error! : " << what << " the log file (logging is stopped for this thread) : "
                  << path << sync_endl;
        if (fp)
            std::fclose(fp);
        fp = nullptr;
    }

    const char*       prefix;
    std::string       dir, header, path;
    std::vector<char> buffer;
    FILE*             fp      = nullptr;
    uint64_t          count   = 0;
    bool              stopped = false;
};

}  // namespace BinLog
}  // namespace YaneuraOu

#endif  // defined(MOVE_ORDER_LOG) || defined(LMR_LOG)
#endif  // LOG_WRITER_H_INCLUDED
