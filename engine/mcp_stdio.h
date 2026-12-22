// A synchronous MCP stdio client, using private overlapped pipes on Windows.
#pragma once
#include "mcp_http.h"
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
#include <algorithm>
#include <cwchar>
#include <vector>

namespace slip_mcp {
struct Stdio {
    explicit Stdio(const std::vector<std::string> &argv) {
        if (argv.empty()) fail("Missing MCP executable");
        const std::wstring exe = wide(argv[0]);
        if (!absolute(exe)) fail("MCP executable must have an absolute path");
        std::wstring command = quoted(exe);
        for (size_t i = 1; i < argv.size(); ++i) command += L" " + quoted(wide(argv[i]));
        if (command.size() >= 32767) fail("MCP command line too long");
        auto environment = child_environment();

        Handle child_in, child_out, child_err;
        pipe(input, child_in, false);
        pipe(output, child_out, true);
        SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
        child_err.value = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                      &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (!child_err.valid()) fail("MCP stderr setup failed");

        job.value = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!job.valid() || !SetInformationJobObject(job.value, JobObjectExtendedLimitInformation,
                                                    &limits, sizeof limits))
            fail("MCP job setup failed");

        Attributes attrs;
        HANDLE handles[] = {child_in.value, child_out.value, child_err.value};
        if (!UpdateProcThreadAttribute(attrs.value, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                       handles, sizeof handles, nullptr, nullptr))
            fail("MCP handle inheritance setup failed");
        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof startup;
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = child_in.value;
        startup.StartupInfo.hStdOutput = child_out.value;
        startup.StartupInfo.hStdError = child_err.value;
        startup.lpAttributeList = attrs.value;
        PROCESS_INFORMATION pi{};
        DWORD flags = CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT;
        if (!CreateProcessW(exe.c_str(), command.data(), nullptr, nullptr, TRUE, flags,
                            environment.data(), nullptr, &startup.StartupInfo, &pi))
            fail("MCP process launch failed");
        Handle process(pi.hProcess), thread(pi.hThread);
        // The child cannot create descendants until it belongs to our job.
        if (!AssignProcessToJobObject(job.value, process.value)) {
            TerminateProcess(process.value, 1);
            fail("MCP process job assignment failed");
        }
        if (ResumeThread(thread.value) == (DWORD)-1) fail("MCP process start failed");
    }

    Stdio(const Stdio &) = delete;
    Stdio &operator=(const Stdio &) = delete;
    ~Stdio() { job.close(); }

    std::string post(const std::string &body, int id) {
        try {
            if (!job.valid()) fail("MCP process unavailable");
            if (body.size() >= limit || body.find_first_of("\r\n") != std::string::npos)
                fail("Invalid or oversized MCP request");
            const ULONGLONG deadline = GetTickCount64() + 30000;
            Handle event(CreateEventW(nullptr, TRUE, FALSE, nullptr));
            if (!event.valid()) fail("MCP pipe event setup failed");
            std::string wire = body + '\n';
            for (size_t sent = 0; sent < wire.size();)
                sent += transfer(input.value, event.value, wire.data() + sent,
                                 (DWORD)(wire.size() - sent), true, deadline);
            if (!id) return {};

            size_t total = pending.size();
            for (;;) {
                size_t end = pending.find('\n');
                if (end != std::string::npos) {
                    std::string line = pending.substr(0, end);
                    pending.erase(0, end + 1);
                    if (matches(line, id)) return line;
                    continue;
                }
                if (total >= limit) fail("MCP response too large");
                char buffer[8192];
                DWORD count = (DWORD)std::min(sizeof buffer, limit - total);
                DWORD read = transfer(output.value, event.value, buffer, count, false, deadline);
                pending.append(buffer, read);
                total += read;
            }
        } catch (...) {
            job.close();
            throw;
        }
    }

private:
    static constexpr size_t limit = 1024 * 1024;
    [[noreturn]] static void fail(const char *message) { throw std::runtime_error(message); }

    struct Handle {
        HANDLE value = nullptr;
        explicit Handle(HANDLE h = nullptr) : value(h) {}
        bool valid() const { return value && value != INVALID_HANDLE_VALUE; }
        void close() { if (valid()) CloseHandle(value); value = nullptr; }
        ~Handle() { close(); }
        Handle(const Handle &) = delete;
        Handle &operator=(const Handle &) = delete;
    };
    Handle input, output, job;
    std::string pending;

    struct Attributes {
        std::vector<unsigned char> storage;
        LPPROC_THREAD_ATTRIBUTE_LIST value = nullptr;
        Attributes() {
            SIZE_T size = 0;
            InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
            if (!size) fail("MCP process attributes setup failed");
            storage.resize(size);
            auto list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
            if (!InitializeProcThreadAttributeList(list, 1, 0, &size))
                fail("MCP process attributes setup failed");
            value = list;
        }
        ~Attributes() { if (value) DeleteProcThreadAttributeList(value); }
    };

    static std::wstring wide(const std::string &s) {
        if (s.empty()) return {};
        if (s.size() >= 32767 || s.find('\0') != std::string::npos) fail("Invalid MCP argument");
        int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int)s.size(), nullptr, 0);
        if (!size) fail("Invalid UTF-8 MCP argument");
        std::wstring w(size, L'\0');
        if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int)s.size(), w.data(), size))
            fail("Invalid UTF-8 MCP argument");
        return w;
    }

    static bool absolute(const std::wstring &s) {
        auto slash = [](wchar_t c) { return c == L'\\' || c == L'/'; };
        return (s.size() > 2 && s[1] == L':' && slash(s[2])) ||
               (s.size() > 2 && slash(s[0]) && slash(s[1]));
    }

    // MSVC/CommandLineToArgvW escaping, including backslashes before quotes and at the end.
    static std::wstring quoted(const std::wstring &s) {
        std::wstring result = L"\"";
        size_t backslashes = 0;
        for (wchar_t c : s) {
            if (c == L'\\') { ++backslashes; continue; }
            result.append(c == L'"' ? 2 * backslashes + 1 : backslashes, L'\\');
            result += c;
            backslashes = 0;
        }
        result.append(2 * backslashes, L'\\');
        result += L'"';
        return result;
    }

    static std::vector<wchar_t> child_environment() {
        struct Environment {
            LPWCH value = GetEnvironmentStringsW();
            ~Environment() { if (value) FreeEnvironmentStringsW(value); }
        } env;
        if (!env.value) fail("MCP environment setup failed");
        std::vector<wchar_t> block;
        for (auto entry = env.value; *entry; entry += std::wcslen(entry) + 1) {
            if (_wcsnicmp(entry, L"ENGINE_MCP_", 11) == 0) continue;
            block.insert(block.end(), entry, entry + std::wcslen(entry) + 1);
        }
        if (block.empty()) block.push_back(L'\0');
        block.push_back(L'\0');
        return block;
    }

    static void pipe(Handle &parent, Handle &child, bool read) {
        unsigned char random[16];
        if (BCryptGenRandom(nullptr, random, sizeof random, BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0)
            fail("MCP pipe name generation failed");
        std::wstring name = L"\\\\.\\pipe\\slipstream-mcp-";
        for (unsigned char c : random) {
            name += L"0123456789abcdef"[c >> 4];
            name += L"0123456789abcdef"[c & 15];
        }
        DWORD mode = (read ? PIPE_ACCESS_INBOUND : PIPE_ACCESS_OUTBOUND) | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE;
        parent.value = CreateNamedPipeW(name.c_str(), mode, PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT |
                                       PIPE_REJECT_REMOTE_CLIENTS, 1, 8192, 8192, 0, nullptr);
        if (!parent.valid()) fail("MCP pipe setup failed");
        SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
        // Opening the client end connects it to the private server instance immediately.
        child.value = CreateFileW(name.c_str(), read ? GENERIC_WRITE : GENERIC_READ, 0, &sa,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (!child.valid()) fail("MCP pipe connection failed");
    }

    DWORD transfer(HANDLE pipe, HANDLE event, char *buffer, DWORD size, bool write, ULONGLONG deadline) {
        if (GetTickCount64() >= deadline) fail("MCP stdio timeout");
        OVERLAPPED operation{};
        operation.hEvent = event;
        ResetEvent(event);
        DWORD count = 0;
        BOOL done = write ? WriteFile(pipe, buffer, size, &count, &operation)
                          : ReadFile(pipe, buffer, size, &count, &operation);
        if (!done) {
            if (GetLastError() != ERROR_IO_PENDING) fail("MCP pipe I/O failed");
            const ULONGLONG now = GetTickCount64();
            DWORD remaining = now < deadline ? (DWORD)(deadline - now) : 0;
            if (WaitForSingleObject(event, remaining) != WAIT_OBJECT_0) {
                job.close();
                CancelIoEx(pipe, &operation);
                // Drain the cancelled local pipe operation before its stack buffer goes out of scope.
                GetOverlappedResult(pipe, &operation, &count, TRUE);
                fail("MCP stdio timeout");
            }
            if (!GetOverlappedResult(pipe, &operation, &count, FALSE)) fail("MCP pipe I/O failed");
        }
        if (!count) fail("MCP pipe closed");
        return count;
    }

    static bool matches(const std::string &line, int id) {
        if (!JStrict::whole(line)) fail("Invalid MCP stdio JSON");
        JParse parser{line.data(), line.data() + line.size()};
        const JVal value = parser.val();
        if (!parser.ok || value.t != JVal::Obj) fail("Invalid MCP stdio JSON");
        const JVal *response_id = value.get("id");
        return response_id && response_id->t == JVal::Num && response_id->n == id &&
               (value.has("result") || value.has("error"));
    }
};
}
