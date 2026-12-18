"""Plain-language labels for model features.

Hand-written from the column names: the dataset's HomeCredit_columns_description.csv was not
available. Only features that often reach an applicant's top five are listed. Where a name does not
say what a column means, the label stays neutral. Protected features have no label, because they are
never given as reasons. `DAYS_EMPLOYED` has no label on purpose: the dataset uses 365243 for
unemployed and retired applicants, and the model reads that value as a number. A label is specific
only if it names something the applicant can look at or change, so labels for scores, ratings,
unnamed documents, the loan type, social circle and education are not.
"""

from typing import NamedTuple


class Label(NamedTuple):
    text: str
    # A reason is specific if it tells the applicant what to look at or change. An external score,
    # the type of loan and the social circle do not, and the policy requires specific reasons.
    specific: bool


NEUTRAL_LABEL = "another item of application data"

# Age and family status, among the model's features. The model uses them; reasons never name them.
PROTECTED_FEATURES = frozenset(
    {"DAYS_BIRTH", "NAME_FAMILY_STATUS", "CNT_CHILDREN", "CNT_FAM_MEMBERS"}
)
PROTECTED_FLAG = "protected: not used as a reason"

FEATURE_LABELS = {
    "EXT_SOURCE_1": Label("a score from an external source (source 1)", specific=False),
    "EXT_SOURCE_2": Label("a score from an external source (source 2)", specific=False),
    "EXT_SOURCE_3": Label("a score from an external source (source 3)", specific=False),
    "AMT_GOODS_PRICE": Label("the price of the goods the loan is for", specific=True),
    "ORGANIZATION_TYPE": Label("the type of organization the applicant works for", specific=True),
    "AMT_CREDIT": Label("the amount of the loan", specific=True),
    # Not specific: the applicant cannot change their education in the short term, and it can act
    # as a socioeconomic proxy.
    "NAME_EDUCATION_TYPE": Label("the applicant's level of education", specific=False),
    "OCCUPATION_TYPE": Label("the applicant's occupation", specific=True),
    "OWN_CAR_AGE": Label("how old the applicant's car is, if any", specific=True),
    "AMT_ANNUITY": Label("the loan repayment amount", specific=True),
    "DAYS_ID_PUBLISH": Label(
        "the time since the applicant's identity document was changed", specific=True
    ),
    "NAME_CONTRACT_TYPE": Label("the type of loan", specific=False),
    "REGION_RATING_CLIENT_W_CITY": Label(
        "a rating of the region and city where the applicant lives", specific=False
    ),
    "AMT_REQ_CREDIT_BUREAU_QRT": Label(
        "the number of recent credit bureau enquiries", specific=True
    ),
    "REG_CITY_NOT_LIVE_CITY": Label(
        "whether the registered city differs from the city of residence", specific=True
    ),
    "DAYS_LAST_PHONE_CHANGE": Label("the time since the applicant changed phone", specific=True),
    "DEF_30_CNT_SOCIAL_CIRCLE": Label(
        "information about the applicant's social circle", specific=False
    ),
    "DEF_60_CNT_SOCIAL_CIRCLE": Label(
        "information about the applicant's social circle", specific=False
    ),
    "DAYS_REGISTRATION": Label(
        "the time since the applicant changed their registration", specific=True
    ),
    "FLAG_DOCUMENT_3": Label("whether a particular document was provided", specific=False),
    "FLAG_DOCUMENT_16": Label("whether a particular document was provided", specific=False),
    "FLAG_DOCUMENT_18": Label("whether a particular document was provided", specific=False),
}


NEUTRAL = Label(NEUTRAL_LABEL, specific=False)


def feature_label(feature: str) -> Label:
    """Return the label of a feature. Its text is never the column name."""
    return FEATURE_LABELS.get(feature, NEUTRAL)
