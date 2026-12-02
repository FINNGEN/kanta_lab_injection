# Unharmonized suggestions

Input `/mnt/disks/data/kanta/engine/kanta_R15_dev_2026_12_01/kanta_R15_dev_2026_12_01.parquet`. 558 groups (test × unit, rows with a numeric value), 3,310,769 rows: 27 decidable with ≥ 1,000 failed rows (145,269 rows), 531 not decidable with ≥ 1,000.

| Result | Confidence | Groups | Rows |
| --- | --- | ---: | ---: |
| Suggest fix | High | 14 | 85,685 |
| Suggest fix | Medium | 6 | 23,455 |
| Unit is right: no unit fix | High | 3 | 7,686 |
| No unit fits |  | 4 | 28,443 |
| Not decidable: ignored in the harmonisation table |  | 29 | 256,715 |
| Not decidable: not approved in the harmonisation table |  | 63 | 785,594 |
| Not decidable: error in the harmonisation table |  | 17 | 61,263 |
| Not decidable: test not in the harmonisation table |  | 401 | 1,924,402 |
| Not decidable: test has no approved row in the table |  | 4 | 39,830 |
| Not decidable: too few harmonized rows |  | 9 | 59,118 |
| Not decidable: no conversion into the concept's unit |  | 8 | 38,578 |

| Concept | Groups | Rows |
| --- | ---: | ---: |
| Concept taken from the test's other units | 23 | 155,986 |
| Error in the harmonisation table | 17 | 61,263 |
| Ignored in the harmonisation table | 29 | 256,715 |
| Mapped in the table, conversion failed | 16 | 69,663 |
| No concept in the table | 405 | 1,964,232 |
| Not approved in the harmonisation table | 63 | 785,594 |
| Test maps to several concepts | 5 | 17,316 |

## Secondary-injection rules

| Validation | Rules |
| --- | ---: |
| Confirmed | 32 |
| Disagrees | 1 |
| No effect | 9 |
| Not confirmed | 3 |
| Cannot check | 18 |
| Not applied | 2 |
