# DataRevive AI – Dataset Testing Inventory

## Project
Automated Data Cleaning and Recovery Engine

## Dataset 1: Titanic
- Task: Classification
- Original shape: 891 rows × 12 columns
- Target: Survived
- Artificial shape: 893 × 12
- Artificial errors: Missing values, duplicates, invalid ages, inconsistent categories.
- Verification: 10/10 PASS
- Data preservation: 6/6 PASS

## Dataset 2: Adult Census Income
- Task: Classification
- Original shape: 32,561 × 15
- Target: income
- Artificial shape: 32,564 × 15
- Artificial errors: Missing values, duplicates, invalid ages, negative working hours, inconsistent categories.
- Verification: 13/13 PASS

## Dataset 3: Wine Quality
- Task: Regression / Classification
- Red original: 1,599 × 12
- White original: 4,898 × 12
- Target: quality
- Red artificial: 1,601 × 12
- White artificial: 4,900 × 12
- Artificial errors: Missing values, duplicates, invalid alcohol, invalid pH, invalid quality.
- Red verification: 9/9 PASS
- White verification: 9/9 PASS

## Dataset 4: Bank Marketing
- Task: Classification
- Original shape: 45,211 × 17
- Target: y
- Artificial shape: 45,214 × 17
- Artificial errors: Missing values, duplicates, invalid ages, negative campaign, inconsistent categories.
- Verification: 12/12 PASS

## Verification Summary
- Titanic: 10/10 PASS
- Adult Census Income: 13/13 PASS
- Wine Red: 9/9 PASS
- Wine White: 9/9 PASS
- Bank Marketing: 12/12 PASS
- Total: 53/53 PASS
- Titanic data preservation: 6/6 PASS

## Important Testing Notes
1. Original datasets are preserved separately.
2. Natural copies retain naturally occurring data characteristics.
3. Artificial datasets contain controlled, reproducible errors.
4. Expected results are stored as JSON files.
5. Verification scripts compare actual values against expected values.
6. These results validate dataset preparation only.
7. Application-level testing is pending integration.

## Next Phase
Test actual application functionality:
- Dataset upload
- Error detection
- Data cleaning and recovery
- Data quality scoring
- CSV export
- ML evaluation and target accuracy
- AI recommendations
- Final report generation
