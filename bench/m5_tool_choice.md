# Mistral tool-choice candidate

This candidate applies to ordinary Mistral `POST /v1/chat/completions` requests.

| Request field | Behavior |
|---|---|
| Omitted or null `tool_choice`, or `"auto"` | The model receives the declared tools and determines whether to use them. |
| `tool_choice: "none"` | The server validates supplied tool schemas and omits the declarations from the prompt. If the model attempts a tool call, generation ends at its tool marker with `finish_reason: "stop"`. SSE and JSON contain no tool calls. Usage counts through the triggering token. |
| `tool_choice: "required"` or a named tool-choice object | HTTP 400 before queueing. |
| `parallel_tool_calls: false` | HTTP 400 before queueing, including with `tool_choice: "none"`. |
| Omitted or null `parallel_tool_calls`, or `true` | Multiple model-generated tool calls are permitted. |
| Other values of either field | HTTP 400 before queueing. |

With `none`, completed tool exchanges from earlier conversation turns remain part of the chat history. Continuing an assistant prefix that is itself a tool call returns HTTP 400. Text stops remain independent of the tool policy. The internal managed MCP route retains its original admission policy, and Qwen retains its own request and tool handling. Compared to RC2, callers that previously supplied required/named choices or disabled parallel calls now receive an explicit error on Mistral's ordinary chat route.

## CPU regression

Run from the candidate worktree in a VS 2022 x64 Developer PowerShell:

```powershell
New-Item -ItemType Directory .build-choice
py -3.13 -I -B bench/m5_tool_choice_extract.py .build-choice/m5_tool_choice_cpu.h
cl /nologo /std:c++17 /EHsc /O2 /utf-8 /I.build-choice /Fo.build-choice\choice.obj /Fe.build-choice\choice.exe bench\m5_tool_choice_cpu_test.cpp
& .\.build-choice\choice.exe "$env:USERPROFILE/.cache/inferensmotor/mistral5-nano-packed/tok.bin"
```

The test uses the real tokenizer, `Net::post_job`, the candidate Mistral chat hook and the actual emitter and reply methods. It compares default and auto admission, checks the tool-free prompt for none, verifies pre-queue HTTP errors, exercises managed-origin admission, and drives SSE and JSON with synthetic token IDs for two otherwise valid calls. Both formats preserve ordinary visible output and suppress the tool call with none. The test also covers independent text stopping, historical tool context, and an attempted continuation of a tool prefix. It makes no socket connection or model inference.
