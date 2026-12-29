import matplotlib.pyplot as plt
import pytest

from analytics import summary_figures


@pytest.mark.parametrize("name", summary_figures.FIGURES)
def test_figure_is_built_from_the_result_files(name):
    fig = summary_figures.FIGURES[name]()
    texts = [t.get_text() for ax in fig.axes for t in ax.texts] + [t.get_text() for t in fig.texts]
    assert len(texts) > 5 and all(t.strip() for t in texts)
    plt.close(fig)
