.PHONY: pdf figures arxiv clean

figures:
	python3 generate_figures.py
	python3 generate_qualitative_filmstrip.py

pdf: main.tex references.bib
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

arxiv: pdf
	tar -czf sphere_wm_arxiv_v1.tar.gz main.tex main.bbl figures/fig1_architecture.pdf figures/fig2_swm_benchmark.pdf figures/fig3_phase2_libero.pdf figures/fig4_mechanisms.pdf figures/fig5_qualitative_rollouts.pdf figures/fig6_multimodal_babi.pdf figures/fig7_real_rollouts.pdf

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.toc
