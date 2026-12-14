Slipstream - beta for Windows
=============================

This is the engine itself, built, with the chat page it hands out. It is not a demo: it loads your weights and
runs the model on your card. One file, no installer, no CUDA toolkit, no runtime to install. It talks to nothing
but your own machine and listens on 127.0.0.1 only, so nothing outside this computer can reach it.


WHAT YOU NEED

  - An NVIDIA card of the Ampere generation or newer (GeForce RTX 30, 40 or 50 series), and its driver.
    Turing and older cannot run this engine at all: it is built on tensor-core instructions and bf16 that
    arrived with Ampere.
  - About 3 GB of free memory on the card for the 2B model at the context start.bat asks for, and 2.1 GB
    on disk for its files. start.bat sets a 4,096-token context because the engine's own default of 1,024
    is too small for a model that reasons before it answers; lower it there if memory is short.
  - The packed weights. This build serves the 2B model:

        hf download raess1/Slipstream-Qwen3.5-2B --local-dir weights

    Put them in a folder called "weights" beside start.bat, or pass the folder as an argument.


HOW TO START IT

  Double-click start.bat. It opens http://127.0.0.1:8212/ in your browser a few seconds later; if the model is
  still loading, the page says so and keeps trying. Close the console window to stop the engine.

  To run it by hand:

        set V2_Q=s3p5h
        serve.exe <weights folder> 8 8212

  V2_Q matters. Without it the engine reads the 4-bit matrices instead of its own 3.5-bit format and is slower
  than it should be.


WHICH CARDS THIS BINARY WAS BUILT FOR, AND WHICH IT WAS RUN ON

  built and run     sm_120   GeForce RTX 50 series
  built only        sm_89    GeForce RTX 40 series
  built only        sm_86    GeForce RTX 30 series

  The distinction is deliberate. Everything here was compiled for all three, and the engine's own output check
  passes on an RTX 50 card. Nobody on this project has a 30 or 40 series card, so those two paths have been
  compiled and never executed. If you run one of them, the engine prints a line saying which card it found and
  that programmatic dependent launch is off below sm_90, and that is expected.

  If it fails on your card, that is worth reporting, and so is it working:
  https://github.com/robinandreeklund-collab/Slipstreams/issues


IF AN ANSWER NEVER ARRIVES

  This is the most likely thing to go wrong, so read it before you judge the engine by it.

  The model reasons before it answers, and sometimes it does not stop reasoning. You see a long "Thinking" block
  and no answer at all. It happens in two different ways, both measured here:

    - It repeats itself. Asked to name an SI base unit "in three words", it produced 605 lines of reasoning of
      which 49 were distinct, one of them 237 times, and hit the reply limit without answering.
    - It deliberates without committing. Asked what a CUDA graph is, two runs spent 2,400 and 3,800 tokens
      drafting the answer twice inside the reasoning block and never closing it. 35 lines, 34 of them distinct,
      so nothing was repeating - it simply never decided to answer.

  The context this package asks for, 4,096 tokens, removes a hard floor: at the engine's older default of 1,024
  the reply limit arrived while the reasoning was still open every time. It does not remove the behaviour above,
  and a larger context makes that failure dearer rather than rarer, which is why this package does not ask for
  more.

  What works, in order:

    1. Turn reasoning off in the page's settings. This is reliable. The question that looped for 8,155 tokens
       was answered in four with it off; the one that deliberated for 3,800 was answered in 31.
    2. Press stop and ask again, or rephrase. It is not deterministic, so a second try often lands.

  It is the model doing this, not the engine - but the engine cannot damp it either: the sampler has
  temperature, top_p and top_k and no repetition penalty. Whether to add one is an open question in the
  repository, because a penalty costs time on the hot path and nobody has measured how much.


ABOUT THE SPEED YOU WILL SEE

  The page prints two figures under each answer: what arrived at your browser, and what the engine's own clock
  says. They differ by a little and neither is hidden, because a browser that is not painting delivers a stream
  in batches and reads high.

  An answer's rate depends on what is being said. The engine drafts ahead, and a predictable passage is drafted
  better than an argument, so the same model on the same card runs a few per cent apart on different questions.
  The step itself barely moves. The project's own measurements, and how they were taken, are in bench/results/
  in the repository rather than anywhere in this folder.


WHAT IS IN THIS FOLDER

  serve.exe      the engine and its HTTP server
  ui/            the three files of the chat page, which serve.exe reads once at start and hands out
  start.bat      finds the weights, sets V2_Q, starts the engine, opens the page
  README.txt     this file

Source, documents and measurements: https://github.com/robinandreeklund-collab/Slipstreams
