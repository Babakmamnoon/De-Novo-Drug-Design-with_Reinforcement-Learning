# De-Novo-Drug-Design-with_Reinforcement-Learning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Babakmamnoon/De-Novo-Drug-Design-with_Reinforcement-Learning/blob/main/De_Novo_Drug_Design_RL_CSV_Top20.ipynb)

A deep generative chemistry and reinforcement learning pipeline for **target-oriented de novo small-molecule design** using a 2-layer GRU sequence model (`MolecularGRU`) trained on a custom drug dataset and optimized via policy gradient (`REINFORCE` with Prior anchoring) toward a reference ligand scaffold (Gefitinib).

---

## Project Overview

Rather than screening static compound libraries, this project trains a character-level generative recurrent neural network (GRU) on **SMILES** representations of small-molecule drugs and steers molecular generation using a multi-objective reward function[cite: 1]:

* **Chemical Validity & Syntax Learning:** Pretrains a Prior `MolecularGRU` via Maximum Likelihood Estimation (MLE) with SMILES enumeration/randomization so the model learns valid chemical grammar[cite: 1].
* **Multi-Parameter Reward Function:** Scores generated structures using:
  * **Drug-Likeness (`QED`)**
  * **Target Tanimoto Similarity** (Morgan fingerprints, `radius=2`, `2048` bits, peaking around `0.55` to balance scaffold relevance with novel analog exploration)
  * **Physicochemical Alignment** (Molecular Weight centered near `360 Da` and `LogP` centered near `2.5`)[cite: 1]
* **RL Optimization & Filtering:** Updates an RL Agent anchored to the Prior distribution (`SIGMA = 40.0`), then filters generated molecules for **novelty** against the input dataset, **Lipinski's Rule of 5** (`MW <= 500`, `LogP <= 5`, `HBD <= 5`, `HBA <= 10`), and `QED >= 0.50`[cite: 1].
* **Candidate Export & 2D Visualization:** Saves filtered candidates to `de_novo_rl_candidates_top.csv` and renders 2D chemical structures for the **Top 20** candidates in a `4 × 5` grid[cite: 1].

---

## Notebook Pipeline

1. **Environment Setup:** Installs `rdkit`, `torch`, `pandas`, `numpy`, and `matplotlib` and detects GPU/CPU hardware[cite: 1].
2. **CSV Dataset Ingestion & Tokenization:** Loads a CSV file of ~2,100 small-molecule drugs (supporting direct Colab upload or local/Drive file paths), auto-detects the SMILES column, strips salts to keep the largest organic fragment, canonicalizes and deduplicates valid SMILES, applies randomized SMILES augmentation, and builds a character vocabulary[cite: 1].
3. **Prior Model Pretraining:** Trains a 2-layer GRU (`embed_dim=96`, `hidden_dim=384`) using cross-entropy loss[cite: 1].
4. **Reward Definition:** Evaluates chemical validity, `QED`, Tanimoto similarity to `TARGET_LIGAND_SMILES`, `MW`, and `LogP`[cite: 1].
5. **Reinforcement Learning Loop:** Runs policy gradient optimization (`RL_STEPS = 100`, `BATCH_SIZE = 64`) using augmented log-likelihoods (`prior_log_probs + SIGMA * rewards`)[cite: 1].
6. **Training Curves:** Plots mean reward, mean `QED`, and validity rate across RL steps[cite: 1].
7. **Filtering & CSV Export:** Filters for novel, Lipinski-compliant candidates (`QED >= 0.50`), ranks them by `RL_Reward`, and exports `de_novo_rl_candidates_top.csv`[cite: 1].
8. **Top 20 2D Structure Depiction:** Generates 2D molecular structure depictions for the top 20 candidates annotated with rank, reward, `QED`, and target similarity[cite: 1].

---

## Sample Run Results

In a benchmark run on a 2,104-row drug CSV (`1,949` unique valid canonical SMILES expanded to `5,765` training strings with `AUGMENTATION_FACTOR = 2` and a vocabulary of `36` tokens):

* **Prior Pretraining (20 epochs):** Average MLE loss decreased from `1.057` (Epoch 5) to `0.690` (Epoch 20), with sample validity reaching `44%` before RL fine-tuning[cite: 1].
* **RL Optimization (100 steps):** Mean batch reward rose from `0.4197` (Step 10) to `0.5761` (Step 100), validity reached up to `100.0%` (Step 90) and `96.9%` (Step 100), and mean `QED` reached `0.691`[cite: 1].
* **Candidate Yield:** Produced `4,298` unique valid de novo molecules, yielding `3,664` novel, Lipinski-compliant candidates (`QED >= 0.50`), with top `RL_Reward` scores around `0.785–0.836`[cite: 1].

---

## How to Run

1. Click the **Open In Colab** badge above (or open `De_Novo_Drug_Design_RL_CSV_Top20.ipynb` in Google Colab / Jupyter).
2. In **Section 2**, prepare a CSV file containing a SMILES column (e.g., `SMILES`, `smiles`, or `canonical_smiles`) for ~2,100 small-molecule compounds. Keep `USE_COLAB_UPLOAD = True` to upload interactively, or set `USE_COLAB_UPLOAD = False` and point `CSV_FILE_PATH` to your file path[cite: 1].
3. Optionally update `TARGET_LIGAND_SMILES` in **Section 4** to steer generation toward a different reference compound[cite: 1].
4. Run all cells sequentially to train the Prior and RL agent, export `de_novo_rl_candidates_top.csv`, and view the **Top 20** 2D structures[cite: 1].

---

## Tech Stack

* **Deep Learning:** PyTorch (`torch.nn.GRU`)[cite: 1]
* **Cheminformatics:** RDKit (`Chem`, `Descriptors`, `QED`, `AllChem`, `DataStructs`, `Lipinski`, `Draw`)[cite: 1]
* **Data & Visualization:** NumPy, Pandas, Matplotlib[cite: 1]
