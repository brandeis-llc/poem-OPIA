"""
Concreteness scoring utilities for procedural documents.
"""
import html
import spacy

# Global for lazy loading of spacy model
nlp = None

# --- Vocabulary Lists for Advanced Calculation ---
ABSTRACT_VERBS = {"be", "have", "become", "seem", "appear", "exist", "feel", "look", "involve", "concern"}

TOPIC_VERBS = {
    "Food and Entertaining": {
        # "skill": {"cut", "dice", "fold", "shave", "mince", "chop", "julienne", "fillet", "peel", "core", "zest"},
        "skill": {"cut", "dice", "fold", "finely", "shave"},
        "utility": {"select", "choose", "prepare", "improve", "buy", "store", "use", "freeze", "revive", "pick", "find", "get"} # "make", "cook", "bake", "roast", "boil", "fry", "grill", "steam", "mix", "blend", "whisk"},
    },
    "Sports and Fitness": {
        "skill": {"hit", "throw", "kick", "swing", "shoot", "dribble", "pass"},
        "utility": {"run", "jump", "swim", "lift", "train", "play", "compete", "exercise", "stretch"},
    },
    "Hobbies and Crafts": {
        "skill": {"weld", "etch", "engrave", "fold", "glue"},
        "utility": {"play", "take", "defeat", "bear", "act", "be"},  # lots of video game "skills"
    },
    "Home and Garden": {
        "skill": {"plant", "grow", "prune", "harvest", "weed", "mow", "dig"},
        "utility": {"maintain", "decorate"},
    },
    "Cars & Other Vehicles": {
        "skill": {"drive", "steer", "shift", "park"},
        "utility": {"check", "clean"},
    },
    "Health": {
        "skill": {"treat", "cure", "remedy", "diagnose"},
        "utility": {"take", "apply", "use", "prevent", "reduce", "manage"},
    },
}


def calculate_concreteness(goal: str, topic: str) -> float:
    """
    Measures the "concreteness" of a procedural goal.
    This is the main entry point, currently calling the naive implementation.
    """
    return calculate_concreteness_alltopic(goal, topic)


def calculate_concreteness_alltopic(goal: str, topic: str) -> float:
    """
    Measures the "concreteness" of a procedural goal using POS tagging and expanded,
    topic-specific vocabulary lists.
    """
    if topic == 'unknown':
        # garbage data
        return 0.0
    global nlp
    if nlp is None:
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            print("Spacy model 'en_core_web_sm' not found. Please run 'python -m spacy download en_core_web_sm'")
            raise OSError("Spacy model 'en_core_web_sm' not found.")

    doc = nlp(goal.strip().lower())
    
    root_verb = None
    for token in doc:
        if token.pos_ == "VERB" and token.dep_ == "ROOT":
            root_verb = token.lemma_
            break
    
    if not root_verb:
        for token in doc:
            if token.pos_ == "VERB":
                root_verb = token.lemma_
                break

    if not root_verb:
        # If no verb found, revert to naive logic which checks the first word
        return calculate_concreteness_naive(goal, topic)

    if root_verb in ABSTRACT_VERBS:
        return 0.1

    topic_skill_verbs = TOPIC_VERBS[topic].get("skill", set())
    topic_utility_verbs = TOPIC_VERBS[topic].get("utility", set())

    if root_verb in topic_skill_verbs:
        return 0.25
        
    if root_verb in topic_utility_verbs:
        return 0.55

    # 4. Check for presence of a direct object (dobj), often indicates a more concrete action
    has_dobj = any(token.dep_ == "dobj" for token in doc)
    if has_dobj:
        return 0.9

    # 5. Fallback for other cases
    if len(list(doc.sents)) > 0 and len(list(doc.sents)[0]) < 4:
        return 0.75
        
    return 1.0


def calculate_concreteness_naive(goal: str, topic: str = None) -> float:
    """
    Measures the "concreteness" of a procedural goal based on simple keyword and length rules.
    
    Args:
        goal: The goal/title of the document
        topic: Optional topic category for context (not used in this implementation)
        
    Returns:
        Float between 0.0 and 1.0 indicating concreteness level.
    """
    # Clean and normalize the goal text
    clean_goal = html.unescape(goal.strip())
    g = clean_goal.lower().split()
    
    if not g:
        return 0.0
        
    main_verb = g[0]
    
    # Cooking/crafting skills - very specific techniques
    if main_verb in ("cut", "dice", "fold", "finely", "shave"):
        return 0.0
        
    # Kitchen hacks and utility documents
    elif main_verb in (
        "select", "choose", "prepare", "improve", "buy", "store", 
        "use", "freeze", "revive", "pick", "find", "get"
    ):
        return 0.5
        
    # Short concrete goals are somewhat concrete but may lack detail
    elif len(g) < 3:
        return 0.75
        
    # Full concrete procedural goals
    else:
        return 1.0


def calculate_concreteness_neural(goal: str, topic: str = None) -> float:
    """
    Measures the "concreteness" of a procedural goal using a neural network model.
    (This is a placeholder for a future implementation)
    """
    # This will be replaced with a call to a transformer-based model.
    raise NotImplementedError("The calculate_concreteness_neural function is not yet implemented.")


def is_concrete(goal: str, topic: str = None, threshold: float = 0.8) -> bool:
    """
    Determines if a goal is considered concrete based on concreteness score.
    
    Args:
        goal: The goal/title of the document
        topic: Optional topic category for context
        threshold: Minimum score to consider concrete (default 0.8)
        
    Returns:
        True if goal is concrete, False otherwise
    """
    return calculate_concreteness(goal, topic) > threshold


def get_concreteness_color(score: float) -> str:
    """
    Get a color code for concreteness visualization.
    
    Args:
        score: Concreteness score between 0.0 and 1.0
        
    Returns:
        CSS color code for the score level
    """
    if score <= 0.25:
        return "#dc3545"  # Red - skill/abstract
    elif score <= 0.55:
        return "#fd7e14"  # Orange - utility/hack
    elif score <= 0.75:
        return "#ffc107"  # Yellow - brief concrete
    else:
        return "#28a745"  # Green - full concrete
