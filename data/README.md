# Molecule sets

Tiny, hand-picked sets of well-known compounds used as toy examples in
notebooks 12–15. Each row is a name, a class label, and a SMILES string.

`molecules.csv` — 200 well-known drugs across several therapeutic classes
(beta-blockers, statins, NSAIDs, benzodiazepines, penicillins, ACE
inhibitors, antidepressants, antihistamines, and others). The larger
classes are used for latent-space maps and clustering in notebook 12.
The full set is the training corpus for the small SMILES VAE in
notebook 15.

`non_drugs.csv` — simple solvents, hydrocarbons and other clearly
non-drug-like molecules, used only as a contrast set in the anomaly
detection notebook (14).

The structures are standard public chemical knowledge. SMILES were
written by hand, canonicalised and checked with RDKit (including a
molecular-weight sanity check against accepted formulae), following
well-known structures as recorded in public compound databases such as
PubChem. The files are bundled here so the notebooks run fully offline —
no download is required.

This is an attribution / provenance note only.
