"""
Core data models for procedural documents.

These models represent the fundamental data structures for procedural documents,
steps, transformations, and entities.
"""
import enum
import html
from dataclasses import dataclass
from typing import Union

# Import concreteness utilities from common utils package
from utils.concreteness import is_concrete as is_concrete_score


STOPWORDS = {
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does',
    'did', 'will', 'would', 'shall', 'should', 'may', 'might', 'must', 'can', 'could', 'of', 'in', 'on', 'at',
    'to', 'from', 'with', 'by', 'as', 'for', 'about', 'between', 'among', 'into', 'onto', 'upon', 'within',
    'through', 'during', 'before', 'after', 'above', 'below', 'over', 'under', 'against', 'across', 'throughout',
    'along', 'around', 'atop', 'beside', 'between', 'beyond', 'inside', 'outside', 'underneath', 'underneath',
}


@dataclass
class Entity(object):
    text: str
    attribute: str

    @property
    def normalized(self):
        lowered = self.text.lower()
        return " ".join(
            [
                word
                for word in lowered.split()
                if word not in STOPWORDS and (self.attribute and word != self.attribute)
            ]
        )


class Scale(enum.Enum):
    """
    Scale is a type of value-range

    From JP new GL book;
    - Nominal scales: composed of sets of categories in which objects are classified;
    - Ordinal scales: indicate the order of the data according to some criterion (a partial ordering over a defined domain). They tell nothing about the distance between units of the scale.
    - Interval scales: have equal distances between scale units and permit statements to be made about those units as compared to other units; there is no zero. Interval scales permit a state- ment of "more than" or "less than" but not of "how many times more."
    - Ratio scales: have equal distances between scale units as well as a zero value. Most measures encountered in daily discourse are based on a ratio scale.

    Also see https://en.wikipedia.org/wiki/Krippendorff%27s_alpha#Difference_functions for `polar` and `circular` scales.
    """

    UNKNOWN = 0
    NOMINAL = 1
    ORDINAL = 2
    INTERVAL = 3
    RATIO = 4
    POLAR = 5
    CIRCULAR = 6


@dataclass
class Attribute(object):
    """
    Attribute is a class representing an attribute of an entity, always
    associated with a scale, which defines the type of values it can take.
    `possible_values` is a list of values that's "seen" during loading
    the dataset
    """

    name: str
    scale: Scale
    possible_values: list[str]


@dataclass
class Transformation(object):
    entity: Union[str, Entity]
    # attribute: Union[str, Attribute]
    attribute: str
    # before: Union[str, State]
    before: str
    # after: Union[str, State]
    after: str


@dataclass
class Step(object):
    text: str
    transformations: list[Transformation]


@dataclass
class Document(object):
    goal: str
    topic: str
    steps: dict[int, Step]
    TOPIC_TO_ID = {
        "Sports and Fitness": 1,
        "Home and Garden": 2,
        "Hobbies and Crafts": 3,
        "Food and Entertaining": 4,
        "Cars & Other Vehicles": 5,
        "Health": 6,
        "unknown": 7,
    }

    def __post_init__(self):
        """
        validation of some values
        """
        self.goal = html.unescape(self.goal)
    
    def __iter__(self):
        return iter(self.steps.keys())

    def __getitem__(self, item):
        return self.steps[item]

    def get(self, item, default=None):
        return self.steps.get(item, default)
    
    @property
    def topic_id(self):
        return self.TOPIC_TO_ID.get(self.topic, self.TOPIC_TO_ID["unknown"])

    @property
    def is_concrete(self):
        """Use common concreteness utility with 0.8 threshold."""
        return is_concrete_score(self.goal, self.topic, threshold=0.8)


@dataclass
class Dataset(object):
    documents: dict[int, Document]

    def __iter__(self):
        return iter(self.documents.keys())

    def __getitem__(self, doc_id):
        return self.documents[doc_id]

    def get(self, doc_id, default=None):
        return self.documents.get(doc_id, default)

    def items(self):
        return self.documents.items()
