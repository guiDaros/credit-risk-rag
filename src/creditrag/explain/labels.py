"""Plain-language labels for model features.

Hand-written from the column names: the dataset's HomeCredit_columns_description.csv was not
available. Only features that often reach an applicant's top five are listed. Where a name does not
say what a column means, the label stays neutral. Protected features have no label, because they are
never given as reasons.
"""

NEUTRAL_LABEL = "another item of application data"

# Age and family status, among the model's features. The model uses them; reasons never name them.
PROTECTED_FEATURES = frozenset(
    {"DAYS_BIRTH", "NAME_FAMILY_STATUS", "CNT_CHILDREN", "CNT_FAM_MEMBERS"}
)
PROTECTED_FLAG = "protected: not used as a reason"

FEATURE_LABELS = {
    "EXT_SOURCE_1": "a score from an external source (source 1)",
    "EXT_SOURCE_2": "a score from an external source (source 2)",
    "EXT_SOURCE_3": "a score from an external source (source 3)",
    "AMT_GOODS_PRICE": "the price of the goods the loan is for",
    "ORGANIZATION_TYPE": "the type of organization the applicant works for",
    "AMT_CREDIT": "the amount of the loan",
    "DAYS_EMPLOYED": "the length of the applicant's current employment",
    "NAME_EDUCATION_TYPE": "the applicant's level of education",
    "OCCUPATION_TYPE": "the applicant's occupation",
    "OWN_CAR_AGE": "how old the applicant's car is, if any",
    "AMT_ANNUITY": "the loan repayment amount",
    "DAYS_ID_PUBLISH": "the time since the applicant's identity document was changed",
    "NAME_CONTRACT_TYPE": "the type of loan",
    "REGION_RATING_CLIENT_W_CITY": "a rating of the region and city where the applicant lives",
    "AMT_REQ_CREDIT_BUREAU_QRT": "the number of recent credit bureau enquiries",
    "REG_CITY_NOT_LIVE_CITY": "whether the registered city differs from the city of residence",
    "DAYS_LAST_PHONE_CHANGE": "the time since the applicant changed phone",
    "DEF_30_CNT_SOCIAL_CIRCLE": "information about the applicant's social circle",
    "DEF_60_CNT_SOCIAL_CIRCLE": "information about the applicant's social circle",
    "DAYS_REGISTRATION": "the time since the applicant changed their registration",
    "FLAG_DOCUMENT_3": "whether a particular document was provided",
    "FLAG_DOCUMENT_16": "whether a particular document was provided",
    "FLAG_DOCUMENT_18": "whether a particular document was provided",
}


def feature_label(feature: str) -> str:
    """Return the label of a feature. Never returns the column name."""
    return FEATURE_LABELS.get(feature, NEUTRAL_LABEL)
