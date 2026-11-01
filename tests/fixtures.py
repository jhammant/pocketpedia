"""Twenty invented articles; no downloaded text or services are needed by tests."""

import array
import math

ARTICLES = [
    (
        1,
        "Pixels",
        "Pixels are tiny samples in a digital picture.\nA pixel stores colour information.",
    ),
    (
        2,
        "Pixels (2015 film)",
        "Pixels is a fictional 2015 film about a lost arcade.\nThe cast includes Mira Vale.\nAda Quartz directed Pixels. The premiere was on 12 March 2015.",
    ),
    (
        3,
        "Pixels (band)",
        "Pixels is a fictional synth band from North Harbour.\nIts members make songs about digital pictures.",
    ),
    (
        4,
        "Ada Quartz",
        "Ada Quartz is a fictional film director.\nQuartz directed Pixels and The Lantern.",
    ),
    (
        5,
        "The Lantern",
        "The Lantern is a fictional novel by Rowan Ash.\nIt is set in North Harbour.",
    ),
    (
        6,
        "The Lantern (film)",
        "The Lantern is a fictional film directed by Ada Quartz.\nIt follows a lighthouse keeper.",
    ),
    (7, "Rowan Ash", "Rowan Ash is a fictional novelist.\nAsh wrote The Lantern in 1999."),
    (
        8,
        "Mira Vale",
        "Mira Vale is a fictional actor born in North Harbour.\nVale appeared in Pixels.",
    ),
    (9, "North Harbour", "North Harbour is a fictional coastal city.\nIts population is 12000."),
    (
        10,
        "Café Lumen",
        "Café Lumen is a fictional café in North Harbour.\nIts motto is “Light for all.”\nIt opened in 1988.",
    ),
    (11, "Silver River", "Silver River is a fictional river.\nIt flows through Moss Valley."),
    (
        12,
        "Moss Valley",
        "Moss Valley is a fictional region with a silver mine.\nIts capital is Stoneford.",
    ),
    (
        13,
        "Stoneford",
        "Stoneford is a fictional town on the Silver River.\nA stone bridge opened in 1901.",
    ),
    (
        14,
        "Colour",
        "Colour is a property of light in this fictional corpus.\nDigital pictures store colour in pixels.",
    ),
    (
        15,
        "Arcade Museum",
        "Arcade Museum is a fictional museum of games.\nIt displays old screens and pixels.",
    ),
    (16, "Winter Orbit", "Winter Orbit is a fictional film by Nia Cedar.\nIt premiered in 2001."),
    (17, "Nia Cedar", "Nia Cedar is a fictional film director.\nCedar directed Winter Orbit."),
    (18, "Glass Moon", "Glass Moon is a fictional satellite.\nIt has a radius of 45 kilometres."),
    (19, "Empty Field", ""),
    (
        20,
        "Long Chronicle",
        "A fictional chronicle of North Harbour.\nThis is its second paragraph.\n"
        + "The keeper records a lantern at the harbour. " * 1200,
    ),
]


class FakeEmbedder:
    def __init__(self):
        self.calls = []
        self.spent = 0.0

    def embed(self, texts, prefix):
        self.calls.append((list(texts), prefix))
        vectors = []
        for text in texts:
            text = text.lower()
            values = [
                3.0 if "pixels" in text else 0.0,
                2.0 if "film" in text or "directed" in text else 0.0,
                1.0,
            ]
            norm = math.sqrt(sum(x * x for x in values))
            vectors.append(array.array("f", [x / norm for x in values]))
        return vectors
