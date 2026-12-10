# -*- coding: utf-8 -*-
"""
Created on Thu Sep 24 21:53:12 2026

@author: Tanner
"""

import matplotlib.pyplot as plt
from os import path
this_dir = path.dirname(path.abspath(__file__))

plt.rcdefaults()
plt.style.use(path.join(this_dir, 'plot_style.mplstyle'))

# fig, ax = plt.subplots(layout='constrained')

# ax.plot([1, 2, 3], label="Test line")

# ax.set_xlabel("X axis")
# ax.set_ylabel("Y axis")
# ax.set_title("Test plot")

# ax.legend()

# plt.show()
