"""Paper II artwork at the MNRAS double-column width."""
import matplotlib as mpl

WIDTH = 508 / 72.27
MOCKS = ("Mock 1", "Mock 2")
SAMPLES = (*MOCKS, "Loa")
BLUE, RED, TEAL = "#0072B2", "#D55E00", "#009E73"
COLOURS = (BLUE, RED, TEAL)
MARKERS = ("o", "s", "D")
LINES = ("-", "--", "-.")
REDSHIFT = ("#383653", "#a37a10", "#217869", "#a1367a")
PAIRS = ("#614994", "#B5730C", "#303030")
CLASSES = ("#92b5ec", "#069aa5", "#ae5015", "#580e39")
PREDICTORS = ("#41335f", "#aa7020")


def apply():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8,
        "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 8,
        "axes.titleweight": "normal", "axes.titlepad": 4,
        "axes.linewidth": .65, "axes.spines.top": True, "axes.spines.right": True,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.top": True, "ytick.right": True,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.minor.width": .5, "ytick.minor.width": .5,
        "lines.linewidth": 1.15, "legend.frameon": False,
        "savefig.dpi": 480, "figure.facecolor": "white",
    })


def panel(index, label):
    return f"({chr(97+index)})  {label}"
