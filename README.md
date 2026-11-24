# Laundry bot

Train and evaluate a two-arm policy that can eventually extract one garment, spread it, fold it, and place it on a stack. The first reproducible target is a fold from a single flat garment in the LeHome simulator. No physical arms are required.

## First GCP run

This is a prepared, unexecuted SkyPilot task. Work from the project root on the Mac. The existing SkyPilot GCP identity and quota will be used when you choose to launch. The template requests one G2 L4 with 16 vCPUs and 600 GB of disk. Use an Ubuntu GPU image with a working NVIDIA driver and Vulkan stack compatible with Isaac Sim 5.1. Confirm the resolved SkyPilot image and driver before a long run. The upstream setup installs system packages with sudo on the VM. An L4 sharing memory between the renderer and policy is an unverified cost-saving configuration. The upstream author used RTX PRO 6000 GPUs for most rollouts. If the single worker exhausts VRAM, try GCP G4 (the full-GPU instance is g4-standard-48) after checking SkyPilot catalog support and quota. An H100 suits later policy training. Isaac Sim 5.1 requires RT cores for rendering.

When ready, preview the resource request and then optionally launch:

```bash
sky launch --dryrun -c laundry-sim sky/lehome-smoke.yaml
sky launch -c laundry-sim -i 10 sky/lehome-smoke.yaml
```

The idle timeout requests autostop. A stopped VM retains disk charges. Before tearing down the cluster, copy the results and revision records. The clone and checkpoint stay on the VM across stops. Local workdir sync contains only this project's small files. Weights, upstream source, and training datasets are absent from the starter project.

```bash
mkdir -p results
rsync -av laundry-sim:laundry-work/lehome_solution/outputs/eval_videos/ results/
rsync -av 'laundry-sim:laundry-work/*revision*.txt' results/
```

Read the summary, then inspect a success and any failure on video. One episode per available held-out long-sleeved top is a smoke test. It cannot estimate the official all-garment success rate. The upstream runner chooses the public unseen set by default. The setup records the upstream Git commit, submodule commits and HF checkpoint revision on first setup. Preserve these with the videos before comparing experiments. Code and assets must be fetched from the VM on first use. Simulator assets come from the current upstream asset release. Pin that release before publishing a benchmark.

[Training data and experiment design](DATA.md) · [Larchenko solution breakdown](references/ilia-larchenko-lehome.md) · [Robotics benchmarks](references/robotics-benchmarks.md)

[Upstream setup and evaluation](https://github.com/IliaLarchenko/lehome_solution) · [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) · [GCP machine specifications](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines) · [SkyPilot task reference](https://docs.skypilot.ai/en/latest/reference/yaml-spec.html)
