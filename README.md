# Reproducibility Project: MADDPG with Architectural Extensions

Course: Reinforcement Learning and Game Theory (Final Project)  
Base Paper: *Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments* (Lowe et al., 2017)

This repository contains a refactored and improved PyTorch implementation of the MADDPG algorithm. We focus on reproducing the key findings in the **Cooperative Communication** (`simple_speaker_listener`) scenario and extending the architecture to improve training stability.

---

##  Key Contributions

Unlike standard reproductions, this project introduces significant architectural improvements to the vanilla MADDPG:

1.  **Code Refactoring**: 
    - The monolithic training loop has been decoupled into modular `_update_critic` and `_update_actor` methods.
    - Type hinting and detailed documentation were added for better readability.
2.  **Architectural Enhancements** (Located in `maddpg/trainer/torch_maddpg.py`):
    - **Layer Normalization**: Integrated to mitigate internal covariate shift in multi-agent environments.
    - **LeakyReLU**: Replaced standard ReLU to prevent the "dying neuron" problem.
    - **Orthogonal Initialization**: Applied to stabilize gradient flow during early training.
3.  **Long-Horizon Analysis**:
    - Extended training to **25,000 episodes** to analyze policy oscillation and long-term convergence (vs. standard 10k-20k).

---

##  Installation

This codebase supports **Python 3.8+** (Tested on Python 3.12 with PyTorch 2.0+).

```bash
# 1. Clone the repository
git clone https://github.com/zengwilliam56-bit/MADDPG-Reproducibility.git
cd MADDPG

# 2. Install dependencies
pip install gym numpy matplotlib seaborn torch torchvision
# Note: Ensure numpy < 2.0 for gym compatibility
pip install "numpy<2.0" 

# 3. Install the Multi-Agent Particle Environment (MPE)
cd multiagent-particle-envs
pip install -e .
cd ..

# 4. Install the MADDPG package
pip install -e .
```

*Note: If you are using Python 3.12, we have fixed the deprecated `imp` module issue in the MPE environment.*

---

##  How to Reproduce

### 1. Initial Reproduction (Short-Horizon)
To verify the core claim that MADDPG outperforms DDPG in cooperative settings (5,000 episodes):

```bash
# Run MADDPG (Ours)
python experiments/torch_train.py --scenario simple_speaker_listener --num-episodes 5000 --exp-name quick_test

# Run DDPG (Baseline)
python experiments/torch_train.py --scenario simple_speaker_listener --num-episodes 5000 --good-policy ddpg --exp-name ddpg_test
```

### 2. Extended Experiment (Long-Horizon)
To evaluate the robustness of our architectural improvements (25,000 episodes):

```bash
# Run Improved MADDPG
python experiments/torch_train.py --scenario simple_speaker_listener --num-episodes 25000 --exp-name final_improved_maddpg

# Run DDPG Baseline
python experiments/torch_train.py --scenario simple_speaker_listener --num-episodes 25000 --good-policy ddpg --exp-name final_improved_ddpg
```

---

##  Results

### 1. Final Performance (25k Episodes)
Our improved architecture achieved a peak reward of **-34.0**, significantly surpassing the DDPG baseline (-62.0) and standard reported values.

![Result](final_report_plot.png)

### 2. Quantitative Comparison
Comparison of converged rewards (averaged over the last 1000 episodes):

![Bar Chart](figure3_barchart.png)

---

##  Code Structure

*   `maddpg/trainer/torch_maddpg.py`: **[CORE MODIFICATION]** Contains the refactored `MLP` class (with LayerNorm/LeakyReLU) and the modularized `MADDPGAgentTrainer`.
*   `experiments/torch_train.py`: Main entry point for training.
*   `plot_final_submission.py`: Script used to generate the figures for the report.

---

## References

1.  Lowe, R., et al. "Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments." NIPS 2017.
2.  Ba, J. L., et al. "Layer Normalization." arXiv 2016.
3.  Original implementation reference: openai/maddpg & snow-wind-001/MADDPG.