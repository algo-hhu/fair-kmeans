"""FairKMeans: sklearn-kompatibler k-means mit Fairness-Nebenbedingung.

Mit "CHANGED" markierte Kommentare zeigen Stellen, die gegenüber der
ursprünglichen Version geändert wurden.
"""

import ctypes
from numbers import Integral, Real
from typing import Any, Optional, Tuple, Union

import numpy as np

# CHANGED (mypy): ArrayLike statt Sequence[...] in den Signaturen, damit
# ndarray, Listen und DataFrames als Eingabe typkorrekt sind
from numpy.typing import ArrayLike

# CHANGED: get_config aus dem öffentlichen Namespace (statt sklearn._config)
from sklearn import get_config

# CHANGED: kmeans_plusplus ist die öffentliche API (sklearn >= 1.3) und
# ersetzt den Aufruf der privaten Methode KMeans._init_centroids
from sklearn.cluster import KMeans, kmeans_plusplus

# CHANGED: check_array / check_random_state aus dem öffentlichen Namespace
from sklearn.utils import check_array, check_random_state

# Hinweis: Interval/StrOptions sind (noch) privat, werden aber für
# _parameter_constraints gebraucht. Das ist der Ort, an dem es bei künftigen
# sklearn-Versionen am ehesten knallt.
from sklearn.utils._param_validation import Interval, StrOptions

# CHANGED: entfernt wurden _openmp_effective_n_threads, row_norms,
# _check_feature_names und _check_sample_weight (alles privat bzw. nicht mehr
# nötig). validate_data setzt n_features_in_/feature_names_in_ selbst.
from sklearn.utils.validation import check_is_fitted, validate_data

import fair_kmeans._core  # type: ignore

# Größter Wert, der sicher in ein C-int passt (Seed wird als c_int übergeben)
_INT32_MAX = int(np.iinfo(np.int32).max)


def _load_library() -> Any:
    """Lädt die C-Bibliothek und konfiguriert die Signatur von fairKMeans."""
    dll = ctypes.cdll.LoadLibrary(fair_kmeans._core.__file__)
    func = dll.fairKMeans

    # CHANGED: restype wird einmal hier gesetzt statt bei jedem Aufruf.
    func.restype = ctypes.c_double

    # CHANGED: argtypes ergänzt. ctypes prüft damit die Typen, statt auf
    # manchen Plattformen still falsche Werte zu übergeben.
    # ACHTUNG: Die Reihenfolge/Typen sind aus dem bisherigen Aufruf in
    # _run_fair_clustering abgeleitet. Bitte einmal mit dem C-Header abgleichen.
    func.argtypes = [
        ctypes.POINTER(ctypes.c_double),  # X
        ctypes.POINTER(ctypes.c_double),  # sample_weight
        ctypes.POINTER(ctypes.c_int32),  # color
        ctypes.c_uint,  # n
        ctypes.c_uint,  # d
        ctypes.c_uint,  # k
        ctypes.c_uint,  # n_colors
        ctypes.c_uint,  # max_iter
        ctypes.c_double,  # tolerance
        ctypes.c_int,  # random_state (seed)
        ctypes.POINTER(ctypes.c_int),  # labels (out)
        ctypes.POINTER(ctypes.c_double),  # centers (in/out)
        ctypes.c_bool,  # update_centers
        ctypes.POINTER(ctypes.c_uint),  # iterations (out)
    ]
    return func


_fair_kmeans_c = _load_library()


class FairKMeans(KMeans):

    # CHANGED (mypy): Typdeklarationen für Attribute, die sklearn bzw. fit()
    # erst später setzen. Reine Annotationen, es entstehen keine Attribute,
    # hasattr()/check_is_fitted verhalten sich unverändert.
    # Behebt [has-type] für cluster_centers_ und _tol.
    cluster_centers_: np.ndarray
    n_iter_: int
    n_colors_: int
    _seed: int
    _tol: float

    _parameter_constraints: dict = {
        "n_clusters": [Interval(Integral, 1, None, closed="left")],
        "init": [StrOptions({"k-means++", "random"})],
        "n_init": [
            StrOptions({"auto"}),
            Interval(Integral, 1, None, closed="left"),
        ],
        "max_iter": [Interval(Integral, 1, None, closed="left")],
        "tol": [Interval(Real, 0, None, closed="left")],
        "verbose": ["verbose"],
        "random_state": ["random_state"],
    }

    def __init__(
        self,
        n_clusters: int,
        init: str = "k-means++",
        n_init: Union[int, str] = "auto",
        max_iter: int = 100,
        tol: float = 1e-4,
        verbose: int = 0,
        random_state: Union[int, np.random.RandomState, None] = None,
    ):
        if not isinstance(init, str):
            raise NotImplementedError(
                "In scikit-learn, the initialization can also be done "
                "with an array-like object. "
                "This will be implemented in future versions."
            )

        # CHANGED: random_state wird unverändert gespeichert (sklearn-Konvention).
        # Vorher wurde hier ein RandomState-Objekt gespeichert und ein Seed aus
        # time() abgeleitet. Das brach get_params()/clone()/GridSearchCV.
        # Der Seed für den C-Code wird jetzt in fit() abgeleitet.
        super().__init__(
            n_clusters=n_clusters,
            init=init,
            n_init=n_init,
            max_iter=max_iter,
            tol=tol,
            verbose=verbose,
            random_state=random_state,
        )

    def check_metatadata_routing(self) -> None:
        if get_config().get("enable_metadata_routing", False):
            raise NotImplementedError(
                "FairKMeans has not yet been tested with metadata routing."
            )

    def _warn_mkl_vcomp(self, n_active_threads: int) -> None:
        """Warn when vcomp and mkl are both present"""
        raise NotImplementedError(
            "scikit-learn is known to have a memory leak on Windows "
            "with MKL, when there are less chunks than available "
            "threads. You can avoid it by setting the environment"
            f" variable OMP_NUM_THREADS={n_active_threads}. "
            "This has not been tested with FairKMeans yet, and "
            "we do not know if it will cause the same problems."
        )

    # CHANGED: neuer Parameter reset. fit() ruft mit reset=True auf (setzt
    # n_features_in_ und feature_names_in_), predict()/score() mit reset=False.
    # Vorher war reset immer True (Default von validate_data), sodass jedes
    # predict() n_features_in_ überschrieben hat und eine falsche Spaltenzahl
    # zu Lesezugriffen außerhalb des Puffers im C-Code führen konnte.
    def _check_X(self, X: ArrayLike, reset: bool = False) -> np.ndarray:
        # CHANGED: accept_sparse=False. Der C-Code braucht dichte, zusammen-
        # hängende float64-Daten (X.ctypes), sparse hätte einen AttributeError
        # statt einer klaren Fehlermeldung ergeben.
        # CHANGED: dtype=np.float64 statt [np.float64] (gleiche Wirkung, aber
        # eindeutig: Integer-Eingaben werden immer nach float64 konvertiert).
        # CHANGED: _check_params_vs_input (privat) entfernt, die Prüfung
        # n_samples >= n_clusters passiert jetzt in fit().
        # CHANGED (mypy): validate_data ist untypisiert (Any). Die Zwischen-
        # variable vermeidet [no-any-return].
        X_checked: np.ndarray = validate_data(
            self,
            X,
            reset=reset,
            accept_sparse=False,
            dtype=np.float64,
            order="C",
            copy=False,
        )
        return X_checked

    def _check_color(self, X: np.ndarray, color: Optional[ArrayLike]) -> np.ndarray:
        if color is None:
            raise ValueError(
                "Please provide a list or array of colors for each point. "
                "In total, at most two colors are allowed."
            )

        # CHANGED: color wird zuerst in ein Array umgewandelt, damit auch
        # Listen/Series/Generatoren-ähnliche Eingaben einheitlich behandelt
        # werden und die Längenprüfung über X.shape[0] läuft.
        # CHANGED (mypy): eigene Variable statt Überschreiben des Parameters.
        color_arr = np.asarray(color)

        if color_arr.ndim != 1 or color_arr.shape[0] != X.shape[0]:
            raise ValueError(
                "Length of colors array should be equal to the number of samples in X."
            )

        un = np.unique(color_arr)
        self.n_colors_ = len(un)

        if not (self.n_colors_ == 2 and un[0] == 0 and un[1] == 1):
            raise NotImplementedError(
                "For now, FairKMeans only supports two colors. "
                "That means that in the colors array only zeros and ones are allowed."
            )

        # CHANGED: explizit int32 (passt zu c_int32), plattformunabhängig
        return np.asarray(color_arr, dtype=np.int32, order="C")

    # CHANGED: komplett ohne die private sklearn-Funktion _check_sample_weight.
    # Rückgabe ist immer ein 1-D, C-zusammenhängendes float64-Array (die C-Seite
    # erwartet double). Ganzzahlige Float-Werte (z. B. 2.0, wie sie pandas oder
    # numpy beim Konvertieren liefern) werden jetzt akzeptiert. Vorher wurde
    # jedes Python-float abgelehnt, auch 2.0.
    def _check_sample_weight_constraints(
        self, X: np.ndarray, sample_weight: Optional[ArrayLike]
    ) -> np.ndarray:
        n_samples = X.shape[0]

        if sample_weight is None:
            return np.ones(n_samples, dtype=np.float64)

        w = check_array(
            sample_weight,
            ensure_2d=False,
            dtype=np.float64,
            input_name="sample_weight",
        )

        if w.ndim != 1 or w.shape[0] != n_samples:
            raise ValueError("sample_weight must be 1-D with one entry per sample.")

        # For now, we only accept integers, because the code was
        # only tested with integer weights
        if np.any(w < 1) or np.any(w != np.floor(w)):
            raise NotImplementedError(
                # CHANGED: Meldung korrigiert, erlaubt sind Gewichte >= 1
                "For now, FairKMeans only supports integer weights greater or equal 1."
            )

        return np.ascontiguousarray(w)

    # CHANGED: Seed für den C-Code wird hier abgeleitet (vorher in __init__).
    # - Ganzzahliges random_state: wird direkt verwendet, wie bisher, damit
    #   bestehende Ergebnisse reproduzierbar bleiben.
    # - Sonst (None oder RandomState): Ableitung aus dem RandomState.
    # Der Wert wird auf den int32-Bereich begrenzt, vorher lief c_int(seed)
    # bei Seeds > 2**31-1 still über (und time() war nicht plattformfest).
    def _derive_seed(self, rng: np.random.RandomState) -> int:
        if isinstance(self.random_state, Integral):
            return int(self.random_state) & _INT32_MAX
        return int(rng.randint(_INT32_MAX))

    # CHANGED: neue Methode, ersetzt KMeans._init_centroids (privat).
    # Nutzt die öffentliche API kmeans_plusplus bzw. eigene Zufallsauswahl.
    # Die Eingaben sind bereits validiert (float64), deshalb kann hier kein
    # Integer-Array mehr in die Cython-Routine gelangen. Das war die Ursache
    # des "Buffer dtype mismatch": row_norms(X) wurde mit dem rohen Input X
    # statt mit dem validierten _X berechnet.
    def _initial_centers(
        self,
        X: np.ndarray,
        sample_weight: np.ndarray,
        rng: np.random.RandomState,
    ) -> np.ndarray:
        if self.init == "k-means++":
            centers, _ = kmeans_plusplus(
                X,
                self.n_clusters,
                sample_weight=sample_weight,
                random_state=rng,
            )
        else:  # "random"
            idx = rng.choice(
                X.shape[0],
                size=self.n_clusters,
                replace=False,
                p=sample_weight / sample_weight.sum(),
            )
            centers = X[idx]

        return np.ascontiguousarray(centers, dtype=np.float64)

    def _run_fair_clustering(
        self,
        X: np.ndarray,
        sample_weight: np.ndarray,
        color: np.ndarray,
        update_centers: bool = False,
    ) -> Tuple[float, np.ndarray]:
        n_samples = X.shape[0]

        # CHANGED: Der C-Code liest/schreibt die Zentren direkt im Speicher.
        # Wir stellen sicher, dass sie float64 und C-zusammenhängend sind.
        # (Bei update_centers=True muss es dasselbe Array sein wie
        # self.cluster_centers_, damit die Updates dort ankommen.)
        if not (
            self.cluster_centers_.dtype == np.float64
            and self.cluster_centers_.flags.c_contiguous
        ):
            self.cluster_centers_ = np.ascontiguousarray(
                self.cluster_centers_, dtype=np.float64
            )

        # Declare c types
        c_array = X.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        c_sample_weight = sample_weight.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        c_color = color.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        c_n = ctypes.c_uint(n_samples)
        c_d = ctypes.c_uint(self.n_features_in_)
        c_k = ctypes.c_uint(self.n_clusters)
        c_n_colors = ctypes.c_uint(self.n_colors_)

        c_random_state = ctypes.c_int(self._seed)

        c_labels = (ctypes.c_int * n_samples)()
        c_centers = self.cluster_centers_.ctypes.data_as(
            ctypes.POINTER(ctypes.c_double)
        )

        # If we want to update the centers, we do many iterations (max_iter)
        if update_centers:
            c_max_iter = ctypes.c_uint(self.max_iter)
        else:
            c_max_iter = ctypes.c_uint(1)

        c_tolerance = ctypes.c_double(self._tol)
        c_update_centers = ctypes.c_bool(update_centers)
        c_iter = ctypes.c_uint()

        # CHANGED: restype/argtypes sind jetzt auf Modulebene gesetzt
        cost = _fair_kmeans_c(
            c_array,
            c_sample_weight,
            c_color,
            c_n,
            c_d,
            c_k,
            c_n_colors,
            c_max_iter,
            c_tolerance,
            c_random_state,
            c_labels,
            c_centers,
            c_update_centers,
            ctypes.byref(c_iter),
        )

        # CHANGED: n_iter_ wird nur noch beim Training aktualisiert. Vorher
        # haben auch predict() und score() n_iter_ erhöht.
        # Zurückgesetzt wird n_iter_ in fit().
        if update_centers:
            self.n_iter_ += c_iter.value

        if cost == -1:
            raise ValueError("The weights of the colors are not balanced.")
        elif cost == -2:
            raise ValueError("The produced assignment is not fair.")
        elif cost == -3:
            raise ValueError("The CapacityScaling algorithm was infeasible.")
        elif cost == -4:
            raise ValueError("The CapacityScaling algorithm was unbounded.")

        # CHANGED: .copy(), damit das Ergebnis nicht auf den ctypes-Puffer zeigt
        labels = np.ctypeslib.as_array(c_labels).copy()

        return cost, labels

    def fit(
        self,
        X: ArrayLike,
        y: Any = None,
        sample_weight: Optional[ArrayLike] = None,
        color: Optional[ArrayLike] = None,
        fast: bool = False,
    ) -> "FairKMeans":
        # Hinweis: _validate_params ist privat, aktuell aber noch nötig.
        # Falls es in einer neuen sklearn-Version verschwindet, hier ansetzen.
        self._validate_params()

        # CHANGED: reset=True setzt n_features_in_ und feature_names_in_
        # (ersetzt _check_feature_names und die manuelle Zuweisung von
        # n_features_in_)
        _X = self._check_X(X, reset=True)

        # CHANGED: eigene Prüfung statt privatem _check_params_vs_input
        if _X.shape[0] < self.n_clusters:
            raise ValueError(
                f"n_samples={_X.shape[0]} should be >= n_clusters={self.n_clusters}."
            )

        _sample_weight = self._check_sample_weight_constraints(_X, sample_weight)
        _color = self._check_color(_X, color)

        # CHANGED: Seed und RandomState werden hier pro fit()-Aufruf erzeugt
        rng = check_random_state(self.random_state)
        self._seed = self._derive_seed(rng)

        if fast:
            # super().fit setzt auch n_iter_ (Iterationen des normalen k-means)
            super().fit(_X, y, _sample_weight)
        else:
            # CHANGED: n_iter_ wird bei jedem fit() zurückgesetzt, sonst
            # summiert es sich über mehrere fit()-Aufrufe auf.
            self.n_iter_ = 0

            # CHANGED: öffentliche API statt _init_centroids; row_norms und
            # _openmp_effective_n_threads werden nicht mehr gebraucht.
            self.cluster_centers_ = self._initial_centers(_X, _sample_weight, rng)

        # Overwrite the tolerance to be the one given by the user
        # In sklearn it is based on the variance of the data
        self._tol = self.tol

        cost, labels = self._run_fair_clustering(
            _X, _sample_weight, _color, update_centers=True
        )

        self.inertia_ = cost

        self.labels_ = labels

        self._n_features_out = len(self.cluster_centers_)

        return self

    def fit_predict(
        self,
        X: ArrayLike,
        y: Any = None,
        sample_weight: Optional[ArrayLike] = None,
        color: Optional[ArrayLike] = None,
    ) -> np.ndarray:
        return self.fit(X=X, y=y, sample_weight=sample_weight, color=color).labels_

    def fit_transform(
        self,
        X: ArrayLike,
        y: Any = None,
        sample_weight: Optional[ArrayLike] = None,
        color: Optional[ArrayLike] = None,
    ) -> Any:

        self.fit(X=X, y=y, sample_weight=sample_weight, color=color)

        # CHANGED: öffentliches transform() statt privatem _transform().
        # transform validiert X selbst (reset=False).
        return self.transform(X)

    def predict(
        self,
        X: ArrayLike,
        y: Any = None,
        sample_weight: Optional[ArrayLike] = None,
        color: Optional[ArrayLike] = None,
    ) -> np.ndarray:
        check_is_fitted(self)

        # CHANGED: reset=False (Default), damit n_features_in_ geprüft und
        # nicht überschrieben wird
        _X = self._check_X(X)
        _sample_weight = self._check_sample_weight_constraints(_X, sample_weight)
        _color = self._check_color(_X, color)

        _, labels = self._run_fair_clustering(
            _X, _sample_weight, _color, update_centers=False
        )

        return labels

    def score(
        self,
        X: ArrayLike,
        y: Any = None,
        sample_weight: Optional[ArrayLike] = None,
        color: Optional[ArrayLike] = None,
    ) -> float:
        check_is_fitted(self)

        # CHANGED: reset=False (Default), siehe predict()
        _X = self._check_X(X)
        _sample_weight = self._check_sample_weight_constraints(_X, sample_weight)
        _color = self._check_color(_X, color)

        cost, _ = self._run_fair_clustering(
            _X, _sample_weight, _color, update_centers=False
        )

        return -cost

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "labels_")
