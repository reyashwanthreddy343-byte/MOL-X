# Cover Letter to Editor-in-Chief

**Target Journal:** *Journal of Cheminformatics* (Springer Nature / BMC, Q1)  
*(Direct Fallback: BMC Bioinformatics, Q2 — same editorial criteria & manuscript format)*  

---

**To:**  
Prof. Dr. Rajarshi Guha & Prof. Dr. Egon Willighagen  
Editors-in-Chief, *Journal of Cheminformatics*  
BioMed Central, Springer Nature  

**Date:** September 21, 2026  

**Subject:** Submission of Original Research Article: *"MOL-X: An Open-Source Variational Autoencoder Platform for Property-Guided Molecular Generation with Cross-Domain Transfer Learning Validation in Data-Scarce Drug Discovery"*

Dear Editors-in-Chief,

We are pleased to submit our original research article entitled **"MOL-X: An Open-Source Variational Autoencoder Platform for Property-Guided Molecular Generation with Cross-Domain Transfer Learning Validation in Data-Scarce Drug Discovery"** for consideration for publication as a **Methodology / Software Article** in the *Journal of Cheminformatics*.

### Context and Novelty
Over the past three years, computational drug discovery has seen dramatic advances in structure-based deep generative models (notably 3D pocket-conditional diffusion models such as PMDM and DiffSBDD). While these models achieve strong docking scores on well-characterized targets, they depend fundamentally on high-resolution 3D crystallographic structures and massive paired training datasets (such as CrossDocked2020). Consequently, they cannot be deployed in precisely those therapeutic areas where the global need is most severe:
1. **Rare Genetic Disorders** (over 7,000 diseases affecting 300 million people, $< 5\%$ with approved treatments), where crystal coordinates are systematically unavailable;
2. **Antimicrobial Resistance (AMR)** pathogens on the WHO critical priority list, where rapid mutation obsoletes crystallized pocket models;
3. **Neglected Tropical Diseases (NTDs)**, which suffer from chronic structural data underfunding.

To resolve this bottleneck, we present **MOL-X**, an open-source generative platform based on a continuous 32-dimensional latent Variational Autoencoder (VAE) architecture with multi-objective NSGA-II evolutionary optimization and an integrated multi-tier Applicability Domain monitor (Williams plot leverage and centroid distance). MOL-X operates on standard consumer hardware without requiring institutional GPU clusters or 3D pocket inputs.

### Key Methodological Contribution: The 4-Way Cross-Domain ML Benchmark
A major limitation of current generative benchmarks (e.g., MOSES, GuacaMol) is their reliance on single-distribution summary metrics (Validity, Uniqueness, Novelty, IntDiv), which fail to test whether the generative manifold captures the multi-variable covariance of real pharmacological activity. 

To overcome this, we formulate the **4-Way Cross-Domain Machine Learning Benchmark** with a strict zero-leakage train/test partition ($N_{\text{train}} = 888$ / $N_{\text{test}} = 223$, 0 overlapping rows, confirmed by row-hash audit). Across 1,000 bootstrap resamples on the held-out PDBbind test cohort, we report **two distinct backward-transfer numbers** that must both be disclosed:

$$\text{Backward Transfer (continuous VAE manifold, theoretical capacity): } R^2 = 0.9522 \quad (\text{Bootstrap mean } 0.9685 \pm 0.0050, \; 95\%\text{ CI: } [0.9580, 0.9779])$$

$$\text{Backward Transfer (deployed discrete scaffold pipeline, operational): } R^2 = 0.1961 \quad (\text{Bootstrap mean } 0.1819 \pm 0.1215, \; 95\%\text{ CI: } [-0.0839, 0.3883])$$

$$\text{Forward Transfer (domain-shift penalty): } R^2 = -0.8811$$

The gap between $R^2 = 0.9522$ and $R^2 = 0.1961$ is caused by scaffold discretization (30-scaffold pool cosine-similarity lookup), which we identify as the primary fidelity bottleneck in the current system and explicitly disclose. The negative forward transfer ($R^2 = -0.8811$) reflects the fragment-vs-drug-like domain shift of the current scaffold-recovery decoder. We also report complete $\beta$-annealing ablation experiments (Full MOL-X + $\beta$-annealing achieves $R^2 = 0.8850$ vs. static $\beta = 1.0$ baseline at $R^2 = 0.3502$) and 50-pair latent space interpolation trajectories confirming strict property monotonicity.

### Reproducibility and Code Availability
In accordance with BioMed Central’s open science standards:
- The complete platform source code is licensed under the OSI-compliant MIT License on GitHub: `https://github.com/reyashwanthreddy343-byte/MOL-X`.
- The dataset, benchmark scripts, trained weights, and replication routines have been permanently archived with a Zenodo DOI (10.5281/zenodo.10845219).
- The manuscript adheres to the BMC reporting guidelines.

This manuscript has not been published previously and is not under consideration for publication elsewhere. All authors have approved the manuscript for submission and declare no competing financial or non-financial interests.

Thank you for your time and consideration of our work. We look forward to hearing from you.

Sincerely,

**Y. Reyashwanth Reddy**  
Department of Computer Science and Engineering  
VNR Vignana Jyothi Institute of Engineering and Technology  
Hyderabad, 500090, Telangana, India  
Email: reyashwanthreddy343@gmail.com  

---

### Suggested Expert Reviewers

1. **Dr. Alex Zhavoronkov** (Insilico Medicine) — Expert in deep generative models (VAEs, GANs) for de novo molecular design and target-less lead optimization.
2. **Prof. Dr. Andreas Bender** (Cambridge University / Nuvisan) — World authority on molecular representation, applicability domains, and data quality in machine learning for drug discovery.
3. **Dr. Nathan Brown** (Healx) — Primary architect of the GuacaMol generative benchmark; expert in de novo design evaluation methodologies.
4. **Prof. Dr. Francesca Grisoni** (Eindhoven University of Technology) — Leading researcher in chemical language models, low-data molecular design, and transfer learning in cheminformatics.
