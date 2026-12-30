# Object-centric event logs

These SQLite files contain the OCEL 2.0 exports produced by OCEL Agent Lab for the case studies in Section 7.6. Open either file directly in an OCEL 2.0 reader. No application setup or model access is required.

| Log | Events | Objects | Event–object links | Object–object links |
| --- | ---: | ---: | ---: | ---: |
| [2025 Abu Dhabi Grand Prix](openf1/ocel2.sqlite) | 1,446 | 1,225 | 5,274 | 3,657 |
| [Chicago Councilmatic](chicago-councilmatic/ocel2.sqlite) | 1,560 | 7,939 | 14,337 | 20,241 |

Counts refer to the stored files. OCEL Agent Lab stores object values known only from a database snapshot separately from the SQLite logs.

## Importing the event logs

PM4Py 2.7.22 omits objects without direct event links and their associated object-to-object relationships during import. This affects all 47 tyre stints in OpenF1 and 2,008 objects in Chicago Councilmatic, including agenda items and sponsorship records. Both imports retain all events and event-to-object links.

If your analysis requires the omitted objects, query the original SQLite files directly. The import leaves these files unchanged. The [export guide](../docs/outputs.md#reading-the-exported-log) shows how to identify the affected objects.

## OpenF1

[OpenF1](https://openf1.org/docs/) supplied the records for the 2025 Abu Dhabi Grand Prix. The input snapshot contains data retrieved on 15 October 2026 from nine API endpoints for meeting `1276` and race session `9839`. OCEL Agent Lab converted the relational snapshot to an event log in a continued run. This file is the study's own extraction. Alessandro Berti published a [separate extraction](https://zenodo.org/records/23879622) of the same race.

For the tyre strategy analysis in Section 7.6.1, use [snapshot_attributes.json](openf1/snapshot_attributes.json) alongside the original SQLite log. OCEL Agent Lab generated both files in the same run. Match each JSON record's `object_id` to `object.ocel_id` in SQLite. For each tyre stint, the attributes `lap_start`, `lap_end`, `compound` and `tyre_age_at_start` come from the OpenF1 `stints` endpoint.

For example, the following query counts the pit stops associated with each lap. It returns 27 links.

```sql
SELECT eo.ocel_object_id AS lap, COUNT(*) AS stops
FROM event AS e
JOIN event_object AS eo ON eo.ocel_event_id = e.ocel_id
JOIN object AS o ON o.ocel_id = eo.ocel_object_id
WHERE e.ocel_type = 'Pit activity observed' AND o.ocel_type = 'Lap'
GROUP BY eo.ocel_object_id;
```

[OpenF1](https://openf1.org/) lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and describes its data as intended for non-commercial use. This independent research project has no affiliation with Formula 1. Rights in underlying race data remain with their holders. Consult the [Formula 1 guidelines on timing data](https://www.formula1.com/en/information/guidelines.4EOKE9RRqevL4niTK9kWyt) before reusing or redistributing those data.

## Chicago Councilmatic

The [Office of the Chicago City Clerk](https://chicago.councilmatic.org/about/) maintains the legislative records collected by [DataMade](https://github.com/datamade/chicago-council-scrapers/releases/tag/nightly). The study used the snapshot retrieved on 15 October 2026. The sample starts with the first 200 bill IDs in lexicographic order from legislative session `2023`. Following foreign keys adds 47 related bills.

The [reduced snapshot file](chicago-councilmatic/snapshot_attributes.json) retains 13 values from the saved query results. It identifies the legislative session (`2023`) and the ordinance in Figure 7.11 (`O2025-0018787`) and supplies names for the City Council and its ten committees. The JSON omits personal names, individual votes and free-text descriptions.

To follow the ordinance in Section 7.6.2, match its JSON `object_id` to `object.ocel_id` in SQLite. Follow the `primary` links in `event_object` to the legislative actions. The SQLite log records `raw_date` and `order` for all 485 actions. Sort by date and use `order` to resolve ties within each bill. To identify the committee, follow the `reference` link from the referral and the `participant` link from the recommendation to the same `Organization` object.

This **diagnostic partial export** comes from saved query results after validation stopped the run. Each vote links to 50 ballot records, which raised the average number of event–object links above the configured threshold. The following query groups the recorded ballots by vote. It returns 99 votes with 50 ballots each.

```sql
SELECT ocel_target_id AS vote, COUNT(*) AS ballots
FROM object_object
WHERE ocel_qualifier = 'ballot_vote_reference'
GROUP BY ocel_target_id;
```

The log includes public legislative descriptions and the names of public officials. The source records retain their original terms. The scraper's software license applies to its code.

## File integrity

From the repository root, run `python -m pytest backend/tests/test_case_study_exports.py` in the [development environment](../README.md#development-setup) to check both files against the archived exports.
