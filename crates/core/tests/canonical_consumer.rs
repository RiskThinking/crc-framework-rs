//! Current numerical documents have one shared admission and query contract.
use crc_framework_core::{CrcError, Numerical};
use serde_json::Value;
const FIXTURES: &str =
    include_str!("../../../python/crc_framework/contracts/numerical/fixtures-1.0.json");

#[test]
fn numerical_admission_and_queries_agree_with_python() {
    let cases: Value = serde_json::from_str(FIXTURES).unwrap();
    for case in cases["accepted"].as_array().unwrap() {
        let numerical = Numerical::from_value(case["document"].clone())
            .unwrap_or_else(|e| panic!("{}: {e}", case["name"]));
        for query in case["queries"].as_array().unwrap() {
            let actual = numerical.quantile(query["probability"].as_f64().unwrap());
            match query["outcome"].as_str() {
                Some("out_of_support") => assert!(
                    matches!(actual, Err(CrcError::OutOfSupport { .. })),
                    "{}",
                    case["name"]
                ),
                Some("positive_infinity") => assert_eq!(actual.unwrap(), f64::INFINITY),
                Some("negative_infinity") => assert_eq!(actual.unwrap(), f64::NEG_INFINITY),
                _ => {
                    let expected = query["value"].as_f64().unwrap();
                    let actual = actual.unwrap();
                    assert!(
                        (actual - expected).abs() <= 2e-10 * expected.abs().max(1.0),
                        "{}: {query}: {actual}",
                        case["name"]
                    );
                }
            }
        }
    }
    for case in cases["rejected"].as_array().unwrap() {
        assert!(
            Numerical::from_value(case["document"].clone()).is_err(),
            "{}",
            case["name"]
        );
    }
    for case in cases["rejected_text"].as_array().unwrap() {
        assert!(Numerical::from_json(case["text"].as_str().unwrap()).is_err());
    }
}

#[test]
fn scientific_admission_agrees_with_python() {
    let cases: Value = serde_json::from_str(include_str!(
        "../../../python/crc_framework/contracts/scientific/fixtures-1.0.json"
    ))
    .unwrap();
    for case in cases["cases"].as_array().unwrap() {
        let result = crc_framework_core::canonical::validate_document(
            case["schema"].as_str().unwrap(),
            &case["document"].to_string(),
        );
        assert_eq!(
            result.is_ok(),
            case["valid"].as_bool().unwrap(),
            "{}: {result:?}",
            case["name"]
        );
    }
}

#[test]
fn numerical_values_read_as_distributions() {
    use crc_framework_core::Distribution;
    let cases: Value = serde_json::from_str(FIXTURES).unwrap();
    let levels: Vec<f64> = (1..1000).map(|i| f64::from(i) / 1000.0).collect();
    for case in cases["accepted"].as_array().unwrap() {
        let numerical = Numerical::from_value(case["document"].clone()).unwrap();
        let law: &dyn Distribution = &numerical;
        let (low, high) = law.probability_support();
        if numerical.is_distribution() {
            assert_eq!((low, high), (0.0, 1.0), "{}", case["name"]);
        }
        for &p in levels.iter().filter(|p| (low..=high).contains(*p)) {
            let x = law.ppf(p).unwrap();
            assert_eq!(x.to_bits(), numerical.quantile(p).unwrap().to_bits());
            if !x.is_finite() {
                continue;
            }
            // The quantile at p is where the cdf first reaches p.
            let (at, below) = (law.cdf(x), law.cdf_below(x));
            assert!(
                below <= p + 1e-9 && p <= at + 1e-9,
                "{}: p {p} x {x} cdf [{below}, {at}]",
                case["name"]
            );
            assert!(
                (law.probability_atom(x) - (at - below)).abs() <= 1e-9
                    || !numerical.is_distribution()
            );
        }
        if !numerical.is_distribution() {
            let outside = law.ppf(low).unwrap() - 1.0;
            if outside < law.ppf(low).unwrap() {
                assert!(law.cdf(outside).is_nan(), "{}", case["name"]);
            }
        }
    }
}

#[test]
fn discrete_counts_read_as_distributions() {
    use crc_framework_core::Distribution;
    use crc_framework_core::metrics::calculate_statistics;
    let numerical = Numerical::from_json(
        r#"{"schema_version":"1.0","object":"distribution","kind":"discrete","values":[358.0,365.0],"probabilities":[0.12,0.88]}"#,
    )
    .unwrap();
    assert_eq!(numerical.cdf(358.0), 0.12);
    assert_eq!(numerical.cdf_below(358.0), 0.0);
    assert_eq!(numerical.cdf(360.0), 0.12);
    assert_eq!(numerical.probability_atom(365.0), 0.88);
    assert_eq!(numerical.ppf(0.12).unwrap(), 358.0);
    assert_eq!(numerical.ppf(0.13).unwrap(), 365.0);
    let statistics = calculate_statistics(&numerical).unwrap();
    assert_eq!((statistics.minimum, statistics.maximum), (358.0, 365.0));
}
