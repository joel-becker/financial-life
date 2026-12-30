from pathlib import Path

import toml

# Read the config file
config = toml.load(Path(__file__).parent / ".streamlit" / "config.toml")

# Extract the color configuration
primary_color = config["theme"]["primaryColor"].strip()
background_color = config["theme"]["backgroundColor"].strip()
secondary_background_color = config["theme"]["secondaryBackgroundColor"].strip()
text_color = config["theme"]["textColor"].strip()

# Define matplotlib style settings
mplstyle = {
    "axes.facecolor": background_color,
    "figure.facecolor": background_color,
    "text.color": text_color,
    "axes.edgecolor": primary_color,
    "axes.labelcolor": primary_color,
    "xtick.color": primary_color,
    "ytick.color": primary_color,
    "figure.autolayout": True,

    'axes.grid': True,
    'grid.color': primary_color,
    'grid.alpha': 0,

    'lines.color': primary_color,
    'patch.facecolor': primary_color,
    'patch.edgecolor': primary_color,
}
