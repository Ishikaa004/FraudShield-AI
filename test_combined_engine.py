
from src.decision.combined_engine import assess_combined_risk


# Low fraud probability + normal transaction
result1 = assess_combined_risk(0.10, 1)
print("Test 1:", result1)

# Low fraud probability + unusual transaction
result2 = assess_combined_risk(0.10, -1)
print("Test 2:", result2)

# High fraud probability + normal transaction
result3 = assess_combined_risk(0.80, 1)
print("Test 3:", result3)
