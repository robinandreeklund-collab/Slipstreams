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

  The model reasons before it answers, and on a question with a constraint it cannot satisfy it can get stuck
  repeating itself inside that reasoning until the reply limit stops it. You see a long "Thinking" block and no
  answer. It is the model doing this, not the engine, and the engine has no repetition penalty to damp it.

  Two things that work, in order:

    1. Press the stop button and ask again, or rephrase. It is not deterministic.
    2. Turn reasoning off in the page's settings. The same question that looped for 8,155 tokens with reasoning
       on was answered in four with it off.

  A measured example, so you know what it looks like rather than guessing: asked to name an SI base unit "in
  three words", the model produced 605 lines of reasoning of which 49 were distinct, one of them 237 times, and
  never reached an answer.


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
