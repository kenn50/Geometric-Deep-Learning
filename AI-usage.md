Here is a breakdown of what we have used AI for:

### Script Generation:

- graph-viz.py
- viser_split-view.py
- viser_test.py
- viser_viz.py
- vibe/*
- AmassViewer package
- Some functions in GDLModules/util.py such as for plotting

### Library modification

- Modified GMVAE to include factorization p(x|z,k)p(z)p(k) instead of p(x|z)p(z|k)p(k) when using parameter "M2" based on paper [arxiv.org/pdf/1406.5298](https://arxiv.org/pdf/1406.5298)

### Other

- VS_code extension copilot has a feature "autocomplete" that has been turned on sometimes.
- Help in idea generation and for explanation.

### Where we have used minimal AI:

- The central model-code such as A_CAE.py and the experimental notebooks (Occasional suggestion by copilot)
- The report (No AI, only grammarly)




### Generel philosophy of AI:

We want to code the important bits ourselves, but for some boilerplate code or plotting, where we wish there was a library for already, we generate such an API using AI.
