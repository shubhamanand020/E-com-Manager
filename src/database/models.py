from sqlalchemy import Column, Float, Integer, String, Date
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


class Campaign(Base):
    __tablename__ = "campaigns"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    product_id = Column(String, nullable=False)
    store_id = Column(String, nullable=False)
    segment = Column(String, nullable=False)
    discount = Column(Float, nullable=False)
    budget = Column(Float, nullable=False)
    start_date = Column(Date, nullable=False)
    end_date = Column(Date, nullable=False)
    status = Column(String, nullable=False, default="Draft")
