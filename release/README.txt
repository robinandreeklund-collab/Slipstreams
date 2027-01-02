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
    on disk for its files. start.bat sets a 4,096-token context explicitly, which is also what the server
    now defaults to: 1,024 is too small for a model that reasons before it answers, and this binary was
    built before that default moved. Lower it in start.bat if memory is short.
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

  The model reasons before it answers, and sometimes it does not stop. You see a long "Thinking" block and no
  answer. It is the model doing this, not the engine, and the engine has no repetition penalty to damp it.

  What works, in order:

    1. Turn reasoning off in the page's settings. This is first because it is the one that always works. The
       same question that ran to 8,155 tokens with reasoning on was answered in four with it off, and another
       that produced nothing in 3,800 was answered in 31.
    2. Press the stop button and ask again, or rephrase. It is not deterministic, so a second try often lands.

  Two different failures look the same from the page and are not, both measured rather than guessed:

    repeating itself                asked for an SI base unit "in three words": 605 lines of reasoning, 49 of
                                    them distinct, one repeated 237 times, no answer in 8,155 tokens.
    reasoning without deciding      asked "In one sentence, what is a CUDA graph?": 35 lines, 34 of them
                                    distinct, the answer drafted twice inside the block and never committed to,
                                    nothing repeated at all, no answer in 3,800 tokens.

  A bigger context does not fix either one. It only makes the failure dearer: the same question has been
  answered at 4,096 tokens of context in 1,699 and has twice produced nothing at all at that same size. What a
  context of 1,024 does is make an answer impossible, which is why start.bat does not use it.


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
