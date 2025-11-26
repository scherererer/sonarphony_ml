# Copyright (c) 2025 Michael P. Scherer
# All rights reserved
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import numpy as np;
from scipy import stats;

from scipy import signal;

from skimage.feature import graycomatrix, graycoprops

import matplotlib.pyplot as plt

def generate_features(X, axis=1):
    means = np.mean(X, axis=axis);
    stds = np.std(X, axis=axis);
    skews = stats.skew(X, axis=axis);
    kurts = stats.kurtosis(X, axis=axis);

    f, power = signal.periodogram(X, axis=axis, scaling='spectrum');

    center_of_mass = np.dot(X, np.arange(len(X))) / np.sum(X);

    bs = X[:,16] if axis==1 else X[16];

    Tmeans = np.mean(X[:16], axis=axis);
    Tstds = np.std(X[:16], axis=axis);
    Tskews = stats.skew(X[:16], axis=axis);
    Tkurts = stats.kurtosis(X[:16], axis=axis);
    _, Tpower = signal.periodogram(X[:16], axis=axis, scaling='spectrum');

    features = np.vstack([means, stds, skews, kurts, np.transpose(power), bs]) if axis==1 else\
            np.hstack([
                [means, stds, skews, kurts, bs, center_of_mass],
                Tpower,
                ]);

    return np.transpose(features);

def generate_transform(samples):
    X = [];

    for i in range(len(samples)):
        X.append(generate_features(samples[i], axis=-1));

    return X;

