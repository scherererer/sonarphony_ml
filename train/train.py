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
import pandas as pd;
import datetime

import matplotlib.pyplot as plt

from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import AdaBoostClassifier

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, matthews_corrcoef

from pickle import dump

from features import generate_features, generate_transform

CLASS_SAND  = 0
CLASS_MUD   = 1
CLASS_ROCKS = 2
CLASS_GRASS = 3
LABELS = [0, 1, 2, 3]
TARGET_NAMES = ['SAND', 'MUD', 'ROCKS', 'GRASS']
#LABELS = [0, 1, 2]
#TARGET_NAMES = ['SAND', 'MUD', 'ROCKS']

def extract(times, lls, samples, keypoints):
    # +/- offset of time from the keypoint
    #TIME_THRESH = datetime.timedelta(0,15);
    TIME_THRESH = datetime.timedelta(0,5);

    X = [];
    y = [];
    t = [];

    for i in range(len(times)):
        for k in keypoints:
            if (k[1] + TIME_THRESH > times[i]) and (k[1] - TIME_THRESH < times[i]):
                y.append(k[0]);
                #X.append(samples[i]);
                X.append(generate_features(samples[i], axis=-1));
                t.append(k[1]);

    return X, y, t;


if __name__ == '__main__':
    ################################################################################################################
    # 2024 Bayou Bonita
    times = np.load("../logset16/Bonita2024-12/Bonita2024-12-times.npy", allow_pickle=True);
    lls = np.load("../logset16/Bonita2024-12/Bonita2024-12-lls.npy", allow_pickle=True);
    samples = np.load("../logset16/Bonita2024-12/Bonita2024-12-samples.npy", allow_pickle=True);

    keypoints = [
        [CLASS_SAND, datetime.datetime(2024, 12, 1, 18, 40, 30, tzinfo=datetime.timezone.utc)],  #DROP69
        [CLASS_SAND, datetime.datetime(2024, 12, 1, 18, 46, 33, tzinfo=datetime.timezone.utc)],  #DROP70
        [CLASS_SAND, datetime.datetime(2024, 12, 1, 18, 54, 17, tzinfo=datetime.timezone.utc)],  #DROP71
        [CLASS_SAND, datetime.datetime(2024, 12, 1, 19, 10, 17, tzinfo=datetime.timezone.utc)],  #DROP75
        [CLASS_ROCKS, datetime.datetime(2024, 12, 1, 19, 39, 30, tzinfo=datetime.timezone.utc)],  #DROP81 Might be more ambiguous?
        [CLASS_SAND, datetime.datetime(2024, 12, 1, 19, 42, 31, tzinfo=datetime.timezone.utc)],  #DROP82a
        ];

    X, y, t = extract(times, lls, samples, keypoints);

    ################################################################################################################
    # 2025 Bayou Bonita
    times = np.load("../logset16/Bonita2025-03/Bonita2025-03-times.npy", allow_pickle=True);
    lls = np.load("../logset16/Bonita2025-03/Bonita2025-03-lls.npy", allow_pickle=True);
    samples = np.load("../logset16/Bonita2025-03/Bonita2025-03-samples.npy", allow_pickle=True);

    keypoints = [
        [CLASS_GRASS, datetime.datetime(2025, 3, 2, 17, 16, 53, tzinfo=datetime.timezone.utc)], #DROP084a grass
        [CLASS_GRASS, datetime.datetime(2025, 3, 2, 17, 17, 50, tzinfo=datetime.timezone.utc)], #DROP084b grass
        [CLASS_GRASS, datetime.datetime(2025, 3, 2, 17, 18, 31, tzinfo=datetime.timezone.utc)], #DROP084c grass
        [CLASS_GRASS, datetime.datetime(2025, 3, 2, 17, 18, 44, tzinfo=datetime.timezone.utc)], #DROP084d grass
        [CLASS_SAND, datetime.datetime(2025, 3, 2, 17, 18, 52, tzinfo=datetime.timezone.utc)], #DROP084e definitely sand
        ];

    X2, y2, t2 = extract(times, lls, samples, keypoints);

    print("Bonita 2025:", len(X2));

    X += X2;
    y += y2;
    t += t2;

    ################################################################################################################
    # 2024 Lake Martin
    times = np.load("../logset16/Martin2024-11/Martin2024-11-times.npy", allow_pickle=True);
    lls = np.load("../logset16/Martin2024-11/Martin2024-11-lls.npy", allow_pickle=True);
    samples = np.load("../logset16/Martin2024-11/Martin2024-11-samples.npy", allow_pickle=True);

    keypoints = [
        [CLASS_MUD, datetime.datetime(2024, 11, 30, 14, 23, 54, tzinfo=datetime.timezone.utc)],
        [CLASS_MUD, datetime.datetime(2024, 11, 30, 14, 24, 20, tzinfo=datetime.timezone.utc)],
        [CLASS_MUD, datetime.datetime(2024, 11, 30, 14, 25, 43, tzinfo=datetime.timezone.utc)],
        ];

    X2, y2, t2 = extract(times, lls, samples, keypoints);

    print("Martin 2024:", len(X2));

    X += X2;
    y += y2;
    t += t2;

    ################################################################################################################
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=1)

    cls = AdaBoostClassifier(n_estimators=200).fit(X_train, y_train)
    y_pred = cls.predict(X_test)

    mislabeled = (y_test != y_pred).sum()
    total = len(X_test)
    print("Mislabeled %d / %d (%.2lf %%)" % (mislabeled, total, float(mislabeled*100)/total));
    print(classification_report(y_test, y_pred, labels=LABELS, target_names=TARGET_NAMES))
    print("Matthews Corrcoef", matthews_corrcoef(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred, labels=cls.classes_);
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=cls.classes_);
    disp.plot();
    plt.show();

    ######################################################

    times = np.load("../logset16/Bonita2024-12/Bonita2024-12-times.npy", allow_pickle=True);
    lls = np.load("../logset16/Bonita2024-12/Bonita2024-12-lls.npy", allow_pickle=True);
    samples = np.load("../logset16/Bonita2024-12/Bonita2024-12-samples.npy", allow_pickle=True);
    X = generate_transform(samples);
    y_pred = cls.predict(X)

    with open("output/super16_2024-12-01.csv", 'w') as out_classes:
        out_classes.write("{}, {}, {}, {}\n".format("Time", "Latitude", "Longitude", "Class"));
        for i in range(len(times)):
            out_classes.write("{}, {}, {}, {}\n".format(times[i].isoformat(), lls[i][0], lls[i][1], y_pred[i]));

    ######################################################

    times = np.load("../logset16/Bonita2025-03/Bonita2025-03-times.npy", allow_pickle=True);
    lls = np.load("../logset16/Bonita2025-03/Bonita2025-03-lls.npy", allow_pickle=True);
    samples = np.load("../logset16/Bonita2025-03/Bonita2025-03-samples.npy", allow_pickle=True);
    X = generate_transform(samples);
    y_pred = cls.predict(X)

    with open("output/super16_Bonita2025-03.csv", 'w') as out_classes:
        out_classes.write("{}, {}, {}, {}\n".format("Time", "Latitude", "Longitude", "Class"));
        for i in range(len(times)):
            out_classes.write("{}, {}, {}, {}\n".format(times[i].isoformat(), lls[i][0], lls[i][1], y_pred[i]));

    ######################################################

    with open("boost_model_2024_bonita16.pkl", "wb") as f:
        dump(cls, f, protocol=5)




