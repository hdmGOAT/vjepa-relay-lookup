"""Shared figure style for the ICWM paper: model colours, occluder colour, fonts, print width.

Palette 1 (petrol + amber), checked with the dataviz validator: all pairs pass CVD (worst dE 16.8) and normal-vision
floors. Fonts: STIX (Times-like, bundled with matplotlib) to match the paper's Times body text. Figures are drawn at
their printed width (ICWM text width 5.5 in) so LaTeX includes them at 1:1 and 7-8 pt text stays 7-8 pt.
"""
import matplotlib.pyplot as plt

TEXTWIDTH = 5.5  # in, icwm.sty
C_V2, C_V21, C_G = "#00809a", "#d27d2d", "#8e4f12"  # V-JEPA 2, V-JEPA 2.1, V-JEPA 2.1 ViT-G
COLORS = {"V-JEPA 2": C_V2, "V-JEPA 2.1": C_V21, "V-JEPA 2.1 ViT-G": C_G}
OCC = "#3a3a3a"  # occluder outlines / corner marks (was teal, too close to V-JEPA 2's petrol)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

RC = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
      "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
      "pdf.fonttype": 42}


def apply():
    plt.rcParams.update(RC)
