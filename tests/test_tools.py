"""Unit tests for deterministic running calculations and safety rules."""

from datetime import date

import pytest

from app.models import (
    BlocSeance,
    RecordRecent,
    RetourSeance,
    Seance,
    SemaineEntrainement,
    StatutSeance,
    TypeSeance,
    TypeSemaine,
)
from app.tools.running_calc import (
    adapter_semaine,
    calculer_allures,
    calculer_allures_depuis_record,
    calculer_totaux_seance,
    calculer_volume_hebdomadaire,
    calculer_vma_depuis_record,
    detecter_alerte_sante,
    determiner_types_semaines,
    estimer_volume_hebdo,
    formater_allure_min_km,
    repartir_volume,
    verifier_recuperation,
)


def test_totaux_incluent_recuperations_trot_entre_repetitions() -> None:
    blocs = [
        BlocSeance(role="echauffement", duree_min=20),
        BlocSeance(
            role="corps", repetitions=10, distance_m=400, allure_cible_s_km=230,
            recup_duree_s=60, recup_type="trot",
        ),
        BlocSeance(role="retour_au_calme", duree_min=10),
    ]
    resultat = calculer_totaux_seance(blocs, 360)
    assert resultat.distance_totale_km == 10.5
    assert resultat.duree_totale_min == pytest.approx(54.33)
    assert "10 × 400 m" in resultat.description
    assert "10.5 km" in resultat.description


@pytest.mark.parametrize("recup_type", ["marche", "arret"])
def test_totaux_recuperation_non_courue(recup_type: str) -> None:
    bloc = BlocSeance(
        role="corps", repetitions=2, distance_m=400,
        allure_cible_s_km=240, recup_duree_s=60, recup_type=recup_type,
    )
    resultat = calculer_totaux_seance([bloc], 360)
    assert resultat.distance_totale_km == 0.8
    assert resultat.duree_totale_min == pytest.approx(4.2)


def test_estimation_distingue_volume_actuel_et_reperes() -> None:
    estimation = estimer_volume_hebdo(16.5, 42.195, 3.25 * 3600, 55)
    assert estimation.volume_actuel_km == 55
    assert estimation.repere_vma_km == (50, 65)
    assert estimation.repere_objectif_km == (70, 90)
    assert estimer_volume_hebdo(14, 10, None).repere_vma_km is None


def test_calculer_allures_convertit_vma_en_secondes_par_kilometre() -> None:
    zones = calculer_allures(15)

    assert zones.endurance_fondamentale.allure_min_sec_km == 343
    assert zones.endurance_fondamentale.allure_max_sec_km == 400
    assert zones.seuil.allure_min_sec_km == 282
    assert zones.seuil.allure_max_sec_km == 300
    assert zones.vma.allure_min_sec_km == 240
    assert zones.vma.allure_max_sec_km == 267


@pytest.mark.parametrize(
    ("allure_sec_km", "expected"),
    [(270, "4:30/km"), (335, "5:35/km"), (60, "1:00/km")],
)
def test_formater_allure_min_km(allure_sec_km: int, expected: str) -> None:
    assert formater_allure_min_km(allure_sec_km) == expected


@pytest.mark.parametrize("vma_kmh", [0, -1, float("inf"), float("nan")])
def test_calculer_allures_rejette_une_vma_invalide(vma_kmh: float) -> None:
    with pytest.raises(ValueError):
        calculer_allures(vma_kmh)


def test_calculer_allures_depuis_un_record_recent() -> None:
    record = RecordRecent(distance_km=5, temps_secondes=1500)

    assert calculer_vma_depuis_record(record) == pytest.approx(13.01, abs=0.02)
    zones = calculer_allures_depuis_record(record)
    assert zones.vma.allure_min_sec_km < zones.endurance_fondamentale.allure_min_sec_km


def test_calculer_volume_hebdomadaire_somme_les_distances() -> None:
    seances = [
        _seance(date(2026, 1, 5), TypeSeance.FOOTING, 6),
        _seance(date(2026, 1, 7), TypeSeance.FRACTIONNE, 8.5),
    ]

    assert calculer_volume_hebdomadaire(seances) == 14.5


def test_repartition_ne_depasse_pas_le_volume_cible() -> None:
    repartition = repartir_volume(
        19.99,
        [TypeSeance.FOOTING, TypeSeance.FRACTIONNE, TypeSeance.SORTIE_LONGUE],
    )

    assert sum(repartition.distances_km) <= 19.99


@pytest.mark.parametrize(
    ("total_semaines", "types_attendus"),
    [
        (1, [TypeSemaine.AFFUTAGE]),
        (2, [TypeSemaine.AFFUTAGE, TypeSemaine.AFFUTAGE]),
        (
            3,
            [TypeSemaine.INTENSE, TypeSemaine.AFFUTAGE, TypeSemaine.AFFUTAGE],
        ),
        (
            4,
            [
                TypeSemaine.INTENSE,
                TypeSemaine.INTENSE,
                TypeSemaine.AFFUTAGE,
                TypeSemaine.AFFUTAGE,
            ],
        ),
        (
            5,
            [
                TypeSemaine.INTENSE,
                TypeSemaine.INTENSE,
                TypeSemaine.INTENSE,
                TypeSemaine.AFFUTAGE,
                TypeSemaine.AFFUTAGE,
            ],
        ),
        (8, [
            TypeSemaine.INTENSE,
            TypeSemaine.INTENSE,
            TypeSemaine.INTENSE,
            TypeSemaine.ASSIMILATION,
            TypeSemaine.INTENSE,
            TypeSemaine.INTENSE,
            TypeSemaine.AFFUTAGE,
            TypeSemaine.AFFUTAGE,
        ]),
    ],
)
def test_determiner_types_semaines_selon_cycle_et_affutage(
    total_semaines: int,
    types_attendus: list[TypeSemaine],
) -> None:
    assert determiner_types_semaines(total_semaines) == types_attendus


def test_recuperation_refuse_deux_seances_intenses_consecutives() -> None:
    result = verifier_recuperation(
        [
            _seance(date(2026, 1, 5), TypeSeance.FRACTIONNE, 8),
            _seance(date(2026, 1, 6), TypeSeance.ALLURE_SPECIFIQUE, 7),
            _seance(date(2026, 1, 8), TypeSeance.FRACTIONNE, 6),
        ]
    )

    assert not result.autorisee
    assert result.dates_consecutives == [(date(2026, 1, 5), date(2026, 1, 6))]


def test_alerte_sante_recommande_reduction_et_avis_medical() -> None:
    alert = detecter_alerte_sante("Douleur aiguë au mollet après la séance")
    conversational_alert = detecter_alerte_sante("Je suis blessé, j'ai mal au genou.")
    no_alert = detecter_alerte_sante("Aucune douleur, seulement un peu de fatigue")
    negated_alert = detecter_alerte_sante("Je n'ai pas mal au genou.")

    assert alert.signal_detecte
    assert alert.reduire_ou_arreter
    assert alert.consulter_professionnel
    assert conversational_alert.signal_detecte
    assert not no_alert.signal_detecte
    assert not negated_alert.signal_detecte


def test_adaptation_ne_modifie_pas_la_semaine_source() -> None:
    seance = _seance(date(2026, 1, 5), TypeSeance.FOOTING, 6)
    semaine = SemaineEntrainement(numero=1, seances=[seance])
    retour = RetourSeance(
        seance_id="2026-01-05",
        statut=StatutSeance.RACCOURCIE,
        rpe=5,
        distance_realisee_km=3,
    )

    adaptation = adapter_semaine(semaine, retour, "", [])

    assert semaine.seances[0].distance_km == 6
    assert adaptation.semaine.seances[0].distance_km == 3


def _seance(jour: date, type_seance: TypeSeance, distance_km: float) -> Seance:
    return Seance(
        date=jour,
        type_seance=type_seance,
        distance_km=distance_km,
        description="Seance test",
    )
