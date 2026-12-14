# Qwen4-35B-A3B on one DGX Spark: the Pentatonic Labs recipe

Qwen4-35B-A3B is a mixture-of-experts model that reads text and images. We are releasing a recipe that serves it on a single NVIDIA DGX Spark, a desk-side machine, so that the model and the documents it reads can stay inside the building.

**What is in it.** The weights, quantised to 4 bits (NVFP4 for the experts, MXFP8 for the other large layers), take about 33 GB where the original takes about 114 GB. The vision tower is untouched. A setup script builds upstream TensorFold at a pinned commit and fetches the weights; a serve script starts an OpenAI-compatible API with tool calls, structured output and image input. The script that made the weights is included too.

**Speed.** On one box, one code-writing conversation decodes at [DECODE_CODE_1] tokens per second, and eight at once reach [DECODE_CODE_8] in total. A 32k-token prompt is read at [PREFILL_32K] tokens per second. [FASTEST]

**Exactness.** Much of the speed comes from drafting: the model's own draft head proposes tokens and the model verifies each one. Speculation should change when tokens arrive, not which tokens arrive, so we check it. Drafted and undrafted servers produced the same text on greedy and seeded prompts, a prompt answered among eight others matched the same prompt answered alone, and switching image support on did not change text replies. The checks ship with the recipe, so you can run them on your own box.

**Room.** One machine holds [LANES] conversations of up to [CONTEXT] tokens each.

**Quality.** On SeesaBench, our leaderboard of office tasks, the recipe scored [SB_DEFAULT] out of 100 at default reasoning effort and [SB_LOW] at low effort; the cloud API's full-precision Qwen4 entry scores [SB_CLOUD]. [SB_SENTENCE: "That matches the cloud model" only if the paired range includes zero.] The suite includes tasks that can only be done by reading a page image. This is our own run with the board's scoring, not a board entry, and the suite is small, so read small gaps with care.

**Limits.** These are 4-bit weights, so replies differ from the full-precision model's. Images in one request share a fixed budget, which means long documents are read at low resolution per page. We have measured one kind of machine.

The recipe is Apache-2.0. It rests on the Qwen team's model, NVIDIA Model Optimizer and Ash Hart's TensorFold. If it behaves differently on your box, open an issue and tell us.
