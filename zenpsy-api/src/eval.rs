//! Borrowed score views without prescribing native result storage.
use alloc::borrow::Cow;
/// Quality ordering; diagnostic features need not have one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Direction {
    /// Higher indicates better quality.
    Higher,
    /// Lower indicates better quality.
    Lower,
    /// No quality ordering is defined.
    Unordered,
}
/// Native output semantics, shared by scalars and maps. No universal range
/// or normalization is imposed.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ScoreSpec {
    /// Stable identifier, unique within an assessment.
    key: Cow<'static, str>,
    /// Quality ordering.
    direction: Direction,
    /// Native unit or scale name.
    unit: Cow<'static, str>,
    /// Defined identical-pair value, if any.
    perfect: Option<f64>,
    /// Whether positive infinity is valid. NaN is never valid.
    positive_infinity: bool,
}
impl ScoreSpec {
    /// Declare a scalar without an assumed identity value or range.
    pub const fn new(key: &'static str, direction: Direction) -> Self {
        Self::new_with_unit(key, direction, "")
    }
    /// Declare a scalar with a static native unit or scale in `const` / `static` contexts.
    pub const fn new_with_unit(
        key: &'static str,
        direction: Direction,
        unit: &'static str,
    ) -> Self {
        Self {
            key: Cow::Borrowed(key),
            direction,
            unit: Cow::Borrowed(unit),
            perfect: None,
            positive_infinity: false,
        }
    }
    /// Replace the stable identifier, including a name computed at runtime.
    pub fn with_key(mut self, key: impl Into<Cow<'static, str>>) -> Self {
        self.key = key.into();
        self
    }
    /// Stable output identifier.
    pub fn key(&self) -> &str {
        &self.key
    }
    /// Native quality ordering.
    pub const fn direction(&self) -> Direction {
        self.direction
    }
    /// Native unit or scale name.
    pub fn unit(&self) -> &str {
        &self.unit
    }
    /// Defined identical-pair value, if any.
    pub const fn perfect(&self) -> Option<f64> {
        self.perfect
    }
    /// Whether positive infinity is accepted as a scalar value.
    pub const fn positive_infinity(&self) -> bool {
        self.positive_infinity
    }
    /// Configure infinity independently of any identical-pair value.
    pub const fn with_positive_infinity(mut self, allowed: bool) -> Self {
        self.positive_infinity = allowed;
        self
    }
    /// Name the native unit or scale.
    pub fn with_unit(mut self, unit: impl Into<Cow<'static, str>>) -> Self {
        self.unit = unit.into();
        self
    }
    /// Set the identical-pair value, permitting positive infinity if specified.
    ///
    /// # Panics
    /// Panics for NaN or negative infinity, which cannot be valid scores.
    pub const fn with_perfect(mut self, value: f64) -> Self {
        assert!(
            !value.is_nan() && value != f64::NEG_INFINITY,
            "invalid identical-pair value"
        );
        self.perfect = Some(value);
        self.positive_infinity = value == f64::INFINITY;
        self
    }
    /// Convert a native scalar or map sample into non-negative lower-is-better
    /// distortion loss (`0.0` = identical to reference).
    ///
    /// Returns `None` for [`Direction::Unordered`], metrics without a finite
    /// [`Self::perfect`] value, or non-finite inputs.
    pub fn loss(&self, value: f64) -> Option<f64> {
        if !value.is_finite() {
            return None;
        }
        let perfect = self.perfect?;
        if !perfect.is_finite() {
            return None;
        }
        let raw = match self.direction {
            Direction::Lower => value - perfect,
            Direction::Higher => perfect - value,
            Direction::Unordered => return None,
        };
        if !raw.is_finite() {
            return None;
        }
        Some(raw.max(0.0))
    }
}
/// Unmodified scalar with borrowed semantics.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Score<'a> {
    /// Scalar meaning.
    pub spec: &'a ScoreSpec,
    /// Native value.
    pub value: f64,
}
impl<'a> Score<'a> {
    /// Borrow a descriptor for a native value.
    pub const fn new(spec: &'a ScoreSpec, value: f64) -> Self {
        Self { spec, value }
    }
    /// Convert this scalar into non-negative lower-is-better distortion loss.
    pub fn loss(&self) -> Option<f64> {
        self.spec.loss(self.value)
    }
}
/// Common access to a concrete assessment. Additional native fields remain
/// accessible on its concrete type. Iteration need not allocate. A successful
/// assessment has at least one uniquely named score, in stable output order.
/// Scores, maps and descriptors remain stable across visits during a borrow;
/// checked validation may revisit them without retaining a separate key set.
pub trait Evaluation {
    /// All scalar outputs and their semantics, headline first when applicable.
    fn scores(&self) -> impl Iterator<Item = Score<'_>>;
    /// Visit scores without allocating an erased iterator. Implementations
    /// overriding this method must expose exactly the same order and values.
    fn visit_scores<'a>(&'a self, visitor: &mut dyn FnMut(Score<'a>)) {
        self.scores().for_each(visitor);
    }
    /// Visit maps without allocating an erased iterator, with the same views
    /// and order as [`Self::maps`].
    fn visit_maps<'a>(&'a self, visitor: &mut dyn FnMut(crate::MapView<'a>)) {
        self.maps().for_each(visitor);
    }
    /// Borrow native map planes when diagnostics were requested. The default
    /// publishes none; a metric without diagnostics must refuse a request.
    /// Native fields remain accessible even when no common map view is exposed.
    fn maps(&self) -> impl Iterator<Item = crate::MapView<'_>> {
        core::iter::empty()
    }
    /// Look up a named scalar in native output order.
    fn score<'a>(&'a self, key: &str) -> Option<Score<'a>> {
        let mut out = None;
        self.visit_scores(&mut |s| {
            if out.is_none() && s.spec.key() == key {
                out = Some(s);
            }
        });
        out
    }
    /// First scalar in native output order.
    fn primary_score<'a>(&'a self) -> Option<Score<'a>> {
        let mut out = None;
        self.visit_scores(&mut |s| {
            if out.is_none() {
                out = Some(s);
            }
        });
        out
    }
    /// Find a native map by exact key without allocating.
    fn map<'a>(&'a self, key: &str) -> Option<crate::MapView<'a>> {
        let mut out = None;
        self.visit_maps(&mut |m| {
            if out.is_none() && m.spec.key() == key {
                out = Some(m);
            }
        });
        out
    }
    /// First native map, without resampling or allocating.
    fn primary_map<'a>(&'a self) -> Option<crate::MapView<'a>> {
        let mut out = None;
        self.visit_maps(&mut |m| {
            if out.is_none() {
                out = Some(m);
            }
        });
        out
    }
}

/// A temporary assessment borrowed during a lending comparison. The view
/// cannot outlive the callback or retain metric scratch. Native typed results
/// remain available from the ordinary owned scoring interface.
#[derive(Clone, Copy)]
pub struct EvaluationRef<'a> {
    inner: &'a dyn EvaluationAccess,
}
impl<'a> EvaluationRef<'a> {
    /// Borrow a concrete assessment without boxing or copying its maps.
    pub fn new<T: Evaluation>(value: &'a T) -> Self {
        Self { inner: value }
    }
    /// Visit every named scalar in native output order.
    pub fn visit_scores(self, mut visitor: impl FnMut(Score<'a>)) {
        self.inner.visit_scores(&mut visitor);
    }
    /// Visit every native map in output order.
    pub fn visit_maps(self, mut visitor: impl FnMut(crate::MapView<'a>)) {
        self.inner.visit_maps(&mut visitor);
    }
    /// Look up a named scalar without allocating.
    pub fn score(self, key: &str) -> Option<Score<'a>> {
        let mut found = None;
        self.visit_scores(|s| {
            if found.is_none() && s.spec.key() == key {
                found = Some(s);
            }
        });
        found
    }
    /// Return the first (headline) scalar without allocating.
    pub fn primary_score(self) -> Option<Score<'a>> {
        let mut found = None;
        self.visit_scores(|s| {
            if found.is_none() {
                found = Some(s);
            }
        });
        found
    }
    /// Look up a named native map without allocating.
    pub fn map(self, key: &str) -> Option<crate::MapView<'a>> {
        let mut found = None;
        self.visit_maps(|m| {
            if found.is_none() && m.spec.key() == key {
                found = Some(m);
            }
        });
        found
    }
    /// Return the first native map without allocating, if any.
    pub fn primary_map(self) -> Option<crate::MapView<'a>> {
        let mut found = None;
        self.visit_maps(|m| {
            if found.is_none() {
                found = Some(m);
            }
        });
        found
    }
}
pub(crate) trait EvaluationAccess {
    fn visit_scores<'a>(&'a self, visitor: &mut dyn FnMut(Score<'a>));
    fn visit_maps<'a>(&'a self, visitor: &mut dyn FnMut(crate::MapView<'a>));
}
impl<T: Evaluation> EvaluationAccess for T {
    fn visit_scores<'a>(&'a self, visitor: &mut dyn FnMut(Score<'a>)) {
        Evaluation::visit_scores(self, visitor);
    }
    fn visit_maps<'a>(&'a self, visitor: &mut dyn FnMut(crate::MapView<'a>)) {
        Evaluation::visit_maps(self, visitor);
    }
}
