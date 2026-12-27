# Cover Letter Draft (1 Page)

**Date:** [Insert submission date]  
**To:** Editor-in-Chief, *Molecular Informatics* (or *Journal of Molecular Graphics and Modelling*)  
**Subject:** Submission of Original Research Article — *"Scaffold-Split Diagnostic Benchmarking of a SELFIES Variational Autoencoder, Ligand-Based Affinity Scoring, and Vina Redocking on PDBbind"*

Dear Editor,

We respectfully submit our manuscript, *"Scaffold-Split Diagnostic Benchmarking of a SELFIES Variational Autoencoder, Ligand-Based Affinity Scoring, and Vina Redocking on PDBbind"*, for consideration as an Original Research Article.

Open-source computational drug-discovery prototypes increasingly couple molecular generation, binding-affinity regression, and docking behind accessible interfaces, yet routinely obscure silent methodological pitfalls: random-split data leakage, posterior collapse in autoregressive sequence variational autoencoders, and metric conflation. Rather than claiming a new state-of-the-art generative architecture, our manuscript contributes a transparent, CPU-reproducible diagnostic benchmark on 9,960 exact Kd/Ki complexes from PDBbind v2020R1 with zero-overlap Bemis–Murcko scaffold splits and separated evaluation tracks.

Key findings reported openly—including negative results—are:
1. Random row splitting inflated ligand-only Pearson *r* by +0.2076 (RandomForest) and +0.2725 (MLP) compared with a protein-cluster proxy split (*r* = 0.7088 vs 0.5669 scaffold vs 0.5012 protein-proxy for RandomForest).
2. RDKit charge and tautomer standardization changed 75.14% of Kd/Ki SMILES and lowered non-zero formal charge counts from 6,041 to 140, exposing non-trivial sensitivity in both FCD and synthetic accessibility.
3. Anti-collapse regularization raised SELFIES GRU VAE KL from 0.0100–0.0114 to 8.1492 nats (encoded-vs-prior accuracy gap 0.0910), yet worsened Fréchet ChemNet Distance (13.4986 vs 7.1995 for a simplified STONED-style baseline), with only 19.49% passing Brenk structural alerts versus 56.09% for training ligands.
4. Fresh-conformer native redocking passed < 2.0 Å on 4 of 5 local receptors (borderline 1HVR: 1.9828 Å; covalent 6LU7: 4.0306 Å), while a 24-complex scoring-power probe showed weak, non-significant correlation with experimental affinity (*r* = -0.3337, *p* = 0.1111).

All scripts, splits, raw JSON/CSV artifacts, 300-dpi figures, and a complete number-to-source traceability table (Table S1) are publicly available under the MIT License at https://github.com/reyashwanthreddy343-byte/MOL-X. This work is purely computational, involves no human or animal subjects, has not been published previously, and is not under consideration elsewhere. Both authors have approved the manuscript.

Thank you for your time and consideration.

Sincerely,

**Mandadi Yeshwanth Reddy** (Corresponding Author)  
Department of Computer Science and Engineering, Keshav Memorial Engineering College, Hyderabad, India  
Email: `reyashwanthreddy343@gmail.com`  
On behalf of co-author **Madichetty Manoj Srivathsal**
