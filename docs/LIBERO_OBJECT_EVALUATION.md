# LIBERO-Object paired closed-loop evaluation

The original PyTorch policy succeeded in **91/100** episodes on the local RTX 4050. The Speed-first deployment succeeded in **94/100** on the physical Jetson Orin NX 16GB. There were four pairs only PyTorch completed and seven only Speed-first completed. The paired exact McNemar test yielded `p = 0.549`, so the measured three-point difference gives limited evidence about a difference in underlying success rates. [Per-episode record](data/libero-object-100.json)

## Matched conditions

Both arms used the same `HuggingFaceVLA/smolvla_libero` checkpoint, its published processors and stored normalization, ten stock Object scenes, their canonical instructions, and fixed initial state indices 0–9 per task. Each episode used seed `42 + state_index`. The arms shared deterministic Gaussian action noise indexed by seed and simulated step. Each saved initial-observation checksum covers the instruction, two RGB views, state and noise. The simulator executed ten actions per prediction, with ten settling steps and a 280-step cap at a nominal 20 Hz. It scored the stock task-specific basket predicate.

The original PyTorch inference path used the upstream model in floating point with ten flow-matching updates. The Speed-first path used selective TensorRT W8A8, an expert CUDA Graph and five flow-matching updates. These results cover the two complete deployments on their respective GPUs. Removing the two states used during Phase 6 development leaves **89/98** and **92/98**, respectively. The original one-action LeRobot protocol separately measured **18/20** across two states per task. [Checkpoint config](https://huggingface.co/HuggingFaceVLA/smolvla_libero/blob/6721902bc4d61e50a3bfdb11dfb4cb626f05d102/config.json) · [SmolVLA paper](https://arxiv.org/html/2506.01844)

The Phase 6.5 runtime comparison uses separate matched input replays for latency, memory, storage and energy, and a separate four-episode held-out set for success. See its report for the board RAM and CUDA allocation measurement boundaries. The public benchmark page shows these two studies separately. [Matched Jetson instrumentation](PHASE6_5_PARETO_REPORT.md)

## Per-task results

| ID | Canonical target | Original PyTorch | Speed-first |
| ---: | --- | ---: | ---: |
| 0 | Alphabet soup | 9/10 | 9/10 |
| 1 | Cream cheese | 10/10 | 10/10 |
| 2 | Salad dressing | 9/10 | 8/10 |
| 3 | BBQ sauce | 9/10 | 9/10 |
| 4 | Ketchup | 10/10 | 10/10 |
| 5 | Tomato sauce | 5/10 | 10/10 |
| 6 | Butter | 10/10 | 10/10 |
| 7 | Milk | 10/10 | 9/10 |
| 8 | Chocolate pudding | 10/10 | 10/10 |
| 9 | Orange juice | 9/10 | 9/10 |
| | **Overall** | **91/100** | **94/100** |

In the separate same-scene probe, Speed-first placed the instructed object in the basket in **9/10** cases using the corresponding stock scenes and **1/10** when the scenes were replaced by the same soup layout. Instructions, state indices and noise schedules stayed paired. This compares five target objects in two starts. The stock soup dashboard goal could register a misplaced instruction as a success and an actual alternate placement as a failure. [Stock scene and goal definitions](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/master/libero/libero/bddl_files/libero_object)
