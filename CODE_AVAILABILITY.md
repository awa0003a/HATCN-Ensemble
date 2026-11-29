# Code availability statement (for the manuscript)

Scientific Reports requires custom code to be deposited in a DOI-assigning repository and linked from the Methods or a Code Availability section.

Suggested text (replace the placeholders after the Zenodo release):

> **Code availability.** The code used to generate the synthetic panel, run the rolling-origin experiments, train the HATCN-Ensemble and the baseline models, and produce all tables and figures is available at https://github.com/[USER]/hatcn-ensemble and is archived at Zenodo (https://doi.org/10.5281/zenodo.[ID]). The real data are weekly weighted ILI values from CDC ILINet, retrieved through the Delphi Epidata API (v5, `fluview_ilinet`, `wili`); the retrieval is part of the code.

LaTeX:

```latex
\section*{Code availability}
The code used to generate the synthetic panel, run the rolling-origin experiments, train HATCN-Ensemble and the baseline models, and produce all tables and figures is available at \url{https://github.com/[USER]/hatcn-ensemble} and is archived at Zenodo (\url{https://doi.org/10.5281/zenodo.[ID]}).
```

Steps to get the DOI:
1. Push the repository to GitHub.
2. Log in to zenodo.org with GitHub, open *Account → GitHub* and switch the repository on.
3. Create a release (e.g. `v1.0.0`) on GitHub. Zenodo archives it and assigns a DOI.
4. Put the DOI into `CITATION.cff` and the manuscript.
