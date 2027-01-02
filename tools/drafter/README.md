# A drafter for tool calls

The engine can hold a second weight set for the DFlash2 drafter and use it for requests that carry `tools`. These scripts made it.

    bash tools/drafter/make.sh        its first lines say what it needs

1. `chat_prompts.py`, `collect.py`: 1,506 ordinary prompts from templates, answered by the engine (845,390 tokens). Half of every step's
   documents, so that the drafter keeps what it could.
2. `toolcalls.py`: the engine invents tool schemas for 100 kinds of business (300 themes, 1,191 functions), writes requests for them (2,899) and
   answers those with calls; 120 small programming jobs where it plays the tools too. Ten of the businesses are held out. No text of
   any test goes in. `--avoid` strikes what resembles a folder of recorded requests; one request was struck so for the published weights.
3. `docs.py` picks the documents; `q4 --taps` writes the hidden states the drafter reads.
4. `train.py` (`dmodel.py` is the drafter in PyTorch): 3,000 steps of 4 documents of 64 blocks, learning rate 1e-4 falling by a cosine, fixed seeds. The loss goes through
   the selector's walk, as the engine picks. The held-out businesses: 3.519 -> 6.126 tokens a round; ordinary text 3.242 -> 3.242.
5. `tools/pack_dflash.py` packs it as the first set.

On one RTX 5090: chat about 10 minutes, tool data 25, hidden states 15, training 13. 40 GB of disk for the hidden states.
The replies are greedy, so another version of the engine gives nearly the same data, not the same bytes; the weights will differ in their last digits.

The same training on ordinary text made unseen subjects worse (3.132 -> 3.021 tokens a round), so there is no second set for that.
