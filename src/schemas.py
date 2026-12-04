from enum import Enum
from pydantic import BaseModel


class Gender(str, Enum):
    MALE = "Male"
    FEMALE = "Female"


class ContractType(str, Enum):
    MONTH_TO_MONTH = "Month-to-month"
    ONE_YEAR = "One year"
    TWO_YEAR = "Two year"


class PaymentMethod(str, Enum):
    ELECTRONIC_CHECK = "Electronic check"
    MAILED_CHECK = "Mailed check"
    BANK_TRANSFER = "Bank transfer (automatic)"
    CREDIT_CARD = "Credit card (automatic)"


class InternetService(str, Enum):
    DSL = "DSL"
    FIBER_OPTIC = "Fiber optic"
    NO_INTERNET = "No internet service"

class CustomerData(BaseModel):
    gender: Gender
    seniorCitizen: bool
    partner: bool
    dependents: bool
    tenure: int
    phoneService: bool
    multipleLines: bool
    internetService: InternetService
    onlineSecurity: bool
    onlineBackup: bool
    deviceProtection: bool
    techSupport: bool
    streamingTV: bool
    streamingMovies: bool
    contract: ContractType
    paperlessBilling: bool
    paymentMethod: PaymentMethod
    monthlyCharges: float
    totalCharges: float


class PredictionResponse(BaseModel):
    result: str
    probability: float = None