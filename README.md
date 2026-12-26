# Low-temperature expansion of the pressure of the one-dimensional circular Riesz gas

Yitzchak Shmalo

The paper is in [`main.pdf`](main.pdf), with its source in `main.tex`. It expands the pressure of the circular Riesz gas in the
inverse temperature, with bounds that are uniform in the number of particles, proves that the thermodynamic limit
exists, and gives the first low-temperature coefficient.

The programs in `code` need Python 3 with NumPy and SciPy.

- `first_coefficient.py` compares the formula for the first coefficient with direct numerical integration.
- `dyson_limit.py` checks the limit of the coefficient as s tends to 0.
- `figure_data.py` computes the data behind the figures of the symbol and of the coefficient.

To build the paper, run `pdflatex main.tex` twice.

DOI: [10.5281/zenodo.25609159](https://doi.org/10.5281/zenodo.25609159)
