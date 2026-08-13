# University H100 Execution Guide

This document outlines the execution plan for the HybridCredit-LLM Phase 2 research inference on the university laboratory GPU cluster.

1. **Local Development:** The repository is developed and validated locally on the student laptop.
2. **Execution Environment:** The university laboratory PC is the intended execution environment. The H100/MIG resource is not assumed to be directly accessible from the student's laptop.
3. **Repository Transfer:** The repository will be cloned onto the laboratory PC.
4. **Environment Validation:** Upon gaining access, GPU, CUDA, Docker, PyTorch, and vLLM availability will be strictly inspected.
5. **Compute Authorization:** Model loading and inference will only begin after the environment validation is successfully completed.
6. **Experimental Compute:** The N=500 sample size is currently a *proposed* experimental size and is NOT yet an irrevocably authorized compute commitment.
7. **Pre-flight Check:** A small GPU pilot (e.g., N=5) will be performed prior to the full experiment.
8. **Feasibility:** Runtime and GPU-memory measurements from the pilot will determine whether N=500 is practically feasible.

## Intended Future Workflow Conceptualization

```text
PERSONAL LAPTOP
      |
      | Git push
      v
GITHUB
      |
      | git clone
      v
UNIVERSITY LAB PC
      |
      +-- obtain dataset through approved university method
      |
      +-- install/verify environment
      |
      +-- verify CUDA/PyTorch
      |
      +-- determine GPU/MIG allocation
      |
      +-- determine Docker/Jupyter/vLLM availability
      |
      +-- obtain model
      |
      +-- run Phase 2 pilot
      |
      v
H100/MIG
```

The laptop does NOT need direct access to the university H100. GitHub is used exclusively for source/configuration/documentation transfer.
