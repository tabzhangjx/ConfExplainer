import seaborn as sns
from matplotlib import pyplot as plt
from scipy import stats


def corrfunc(x, y, **kws):
    r, p = stats.pearsonr(x, y)
    p_stars = ""
    if p <= 0.05:
        p_stars = "*"
    if p <= 0.01:
        p_stars = "**"
    if p <= 0.001:
        p_stars = "***"
    ax = plt.gca()
    ax.annotate("r = {:.2f} ".format(r) + p_stars, xy=(0.05, 0.8), xycoords=ax.transAxes)


def annotate_colname(x, **kws):
    ax = plt.gca()
    ax.annotate(x.name, xy=(0.05, 0.9), xycoords=ax.transAxes, fontweight="bold", fontsize=20)


def cor_matrix(df, dataset):
    g = sns.PairGrid(df, palette=["red"])
    # Use normal regplot as `lowess=True` doesn't provide CIs.
    g.map_upper(sns.regplot, scatter_kws={"s": 10})
    g.map_diag(sns.distplot)
    # g.map_diag(annotate_colname)
    g.map_lower(sns.kdeplot)  # , cmap='Blues_d')
    g.map_lower(corrfunc)
    # Remove axis labels, as they're in the diagonals.
    # for ax in g.axes.flatten():
    #     ax.set_ylim(-1, 1)
    #     # ax.set_xlabel('')
    g.fig.subplots_adjust(wspace=0, hspace=0)
    plt.savefig("corr_" + dataset + ".png")
    return g
