# X drafts

Images suggested: post 1 a terminal showing `./setup.sh && ./serve.sh`; post 4 the decode table; post 6 the leaderboard rows.

## Labs account thread (@WeArePentatonic)

**1**
Qwen4-35B-A3B, reading text and images, on one DGX Spark.
Today we're releasing our recipe: 4-bit weights, one setup script, upstream TensorFold, every number with its method.

**2**
The weights are NVFP4 experts and MXFP8 linears: about 33 GB, down from about 114 GB. The vision tower is left as Qwen shipped it. The export script is included, and it needs no calibration data.

**3**
Drafting that doesn't change the answer. The model's own draft head guesses ahead and the model checks every token. Drafted and undrafted output matched: greedy and seeded ([SEEDED]/64), alone and 8 at once.
**only if** the exactness table passes.

**4**
Speed on one box: [DECODE_CODE_1] tokens/s for one person writing code, [DECODE_CODE_8] tokens/s across 8 at once. 32k-token prompts read at [PREFILL_32K] tokens/s.
[FASTEST] **only if** part of the measurement supports it: "The fastest we've measured on one DGX Spark at full accuracy."

**5**
Room to work: [CONTEXT] tokens of context for each of [LANES] conversations on a single box, images included.

**6**
On SeesaBench, our office-work leaderboard, it matches the cloud full-precision Qwen4: [SB_DEFAULT] vs [SB_CLOUD] out of 100. Our own run with the board's scoring.
**only if** the paired range includes zero and the score at the board's time limit supports it.

**7**
Apache-2.0, built on the work of the Qwen team, NVIDIA Model Optimizer and TensorFold. Recipe: github.com/Pentatonic-Labs/qwen4-35b-a3b-recipe

## Philip's quote-post (of the @WeArePentatonic thread)

We wanted a capable model that reads documents and pictures and runs inside a business's own building, on one small box. This is the recipe we landed on for Qwen4-35B-A3B: the weights, the script and the numbers, including how we took them. Try it and tell us where it falls short. Thank you to the Qwen team, to NVIDIA, and to Ash and the TensorFold contributors.
