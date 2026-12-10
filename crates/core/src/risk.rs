#[doc(hidden)]
pub mod climate {
    pub mod utility {
        pub fn get_hazard_limit(index_id: i32) -> f64 {
            match index_id {
                4 => 300.0,
                8 | 2 | 1 => 366.0,
                _ => f64::INFINITY,
            }
        }
    }
}
