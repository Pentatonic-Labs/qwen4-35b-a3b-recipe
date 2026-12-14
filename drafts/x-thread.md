# X drafts

Images suggested: post 1 a terminal showing `./setup.sh && ./serve.sh`; post 4 the decode table; post 6 the leaderboard rows.

## Labs account thread (@WeArePentatonic)

**1**
Qwen4-35B-A3B, reading text and images, on one DGX Spark.
Today we're releasing our recipe: 4-bit weights, one setup script, upstream TensorFold, every number with its method.

**2**
The weights are NVFP4 experts and MXFP8 linears: about 33 GB, down from about 114 GB. The vision tower is left as Qwen shipped it. The export script is included, and it needs no calibration data.

**3**
Drafting that doesn't change the answer. The model's own draft head guesses ahead and the model checks every token. Drafted and undrafted output matched: greedy and seeded (64/64), alone and 8 at once, with images on and off.

**4**
Speed on one box: 94 tokens/s for one person writing code, 331 tokens/s across 8 at once. 32k-token prompts read at 4,090 tokens/s.

**5**
Room to work: one box holds 22 conversations of 131,072 tokens each, or 11 at 262,144, images included.

**6**
On SeesaBench, our office-work leaderboard, it scores 65.0 out of 100 at low reasoning effort and 61.0 at default effort; the cloud-hosted Qwen4 entry scores 65.5. Our own run, with the board's scoring. The difference sits inside the paired uncertainty range.

**7**
Apache-2.0, built on the work of the Qwen team, NVIDIA Model Optimizer and TensorFold. Recipe: github.com/Pentatonic-Labs/qwen4-35b-a3b-recipe

## Philip's quote-post (of the @WeArePentatonic thread)

We wanted a capable model that reads documents and pictures and runs inside a business's own building, on one small box. This is the recipe we landed on for Qwen4-35B-A3B: the weights, the script and the numbers, including how we took them. Try it and tell us where it falls short. Thank you to the Qwen team, to NVIDIA, and to Ash and the TensorFold contributors.
