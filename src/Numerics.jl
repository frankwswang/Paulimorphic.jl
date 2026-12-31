public extendType, evalMagnitude

"""
    toBitIntData(::Type{T}, val::Integer, objName::Symbol=:val, 
                 accessorName::Union{Missing, Symbol}=missing
                 ) where {T<:$BitSInteger} -> 
    T

    toBitIntData(val::Integer, objName::Symbol=:val, 
                 accessorName::Union{Missing, Symbol}=missing) -> 
    Int

Convert `val` to `T` (by default, `Int`), or throw a `DomainError` when `val` is not 
representable by `T`. The error message refers to `val` as `\$objName` if `accessorName` 
is `missing` (the default), and as `\$accessorName(\$objName)` otherwise.
"""
function toBitIntData(::Type{T}, val::Integer, objName::Symbol=:val, 
                      accessorName::MissingOr{Symbol}=missing) where {T<:BitSInteger}
    if !(applicable(T, val) && typemin(T) <= val <= typemax(T))
        valName = ismissing(accessorName) ? "$objName" : "$accessorName($objName)"
        throw(DomainError(val, "Aside from being an `Integer`, `$valName` must also "*
                               "be representable by `$T`."))
    end

    T(val)
end

toBitIntData(val::Integer, objName::Symbol=:val, 
             accessorName::MissingOr{Symbol}=missing) = 
toBitIntData(Int, val, objName, accessorName)

"""
    toBitIntData(::Type{T}, rng::UnitRange{<:Integer}, objName::Symbol=:rng
                 ) where {T<:$BitSInteger} -> 
    UnitRange{T}

    toBitIntData(rng::UnitRange{<:Integer}, objName::Symbol=:rng) -> UnitRange{Int}

Convert `rng` to `UnitRange{T}`, throwing an individual error message when either the 
start or the stop index of `rng` (referred to as `first(\$objName)` or 
`last(\$objName)`, respectively) is not representable by `T`.
"""
function toBitIntData(::Type{T}, rng::UnitRange{<:Integer}, objName::Symbol=:rng
                      ) where {T<:BitSInteger}
    lo = toBitIntData(T, first(rng), objName, :first)
    hi = toBitIntData(T, last(rng), objName, :last)
    lo:hi
end

toBitIntData(rng::UnitRange{<:Integer}, objName::Symbol=:rng) = 
toBitIntData(Int, rng, objName)

"""
    canonicalizeNaN(num::T) where {T<:Union{Complex, Real}} -> T

Return `num` with every floating-point NaN component (verified via `isnan`) replaced by a 
canonical NaN of its own type and leave other components unchanged (including signs of zero 
and infinities). Specifically, `NaN16`, `NaN32` and `NaN64` are used as the canonical 
representations of NaN for corresponding IEEE-754 numeric types; for `BigFloat`, 
`BigFloat(NaN; precision=precision(num))` is constructed; for other `T<:AbstractFloat`, 
they must support `T(NaN)` as a canonical NaN.

# Examples
```jldoctest
julia> $(canonicalizeNaN|>repr)(complex(-NaN, -0.0)) === complex(NaN, -0.0)
true
```
"""
function canonicalizeNaN(num::T) where {T<:Real}
    (num isa AbstractFloat && isnan(num)) ? T(NaN) : num
end

function canonicalizeNaN(c::Complex{T}) where {T<:Real}
    x, y = reim(c)
    Complex{T}(canonicalizeNaN(x), canonicalizeNaN(y))
end

function canonicalizeNaN(num::BigFloat)
    isnan(num) ? BigFloat(NaN; precision=precision(num)) : num
end

canonicalizeNaN(num::Float16) = ifelse(isnan(num), NaN16::Float16, num)

canonicalizeNaN(num::Float32) = ifelse(isnan(num), NaN32::Float32, num)

canonicalizeNaN(num::Float64) = ifelse(isnan(num), NaN64::Float64, num)


"""
    accurateApply(op::Union{typeof(+), typeof(-), typeof(*)}, 
                  lObj::Real, rObj::Real) -> Real

Apply `op` to `lObj` and `rObj` in that order without additional overflow checks.

For a `BigFloat` and a `$BuiltinInteger`, this function uses the full stored floating-point 
value and the exact integer value; it rounds only the result to the working precision of 
`BigFloat`.

Adding integer zero to a `BigFloat` zero or subtracting integer zero from it preserves 
the sign of the `BigFloat` zero. Subtracting a `BigFloat` from integer zero negates 
the `BigFloat` operand. When a nonzero integer and a `BigFloat` are equal, subtracting 
either from the other gives `-0.0` under `RoundDown` and `+0.0` otherwise.

Multiplying a `BigFloat` by `true` rounds it to the working precision. Multiplying it 
by `false` returns zero at that precision with the sign of the `BigFloat` operand, 
even if that operand is infinite or NaN.

When a `Rational` and an `AbstractFloat` promote to `BigFloat`, both operands are converted 
to `BigFloat` before applying `op`. An existing `BigFloat` retains its stored precision. 
The rational is rounded once from its exact value to the working precision, even if 
its numerator exceeds the active MPFR exponent range.

For all other operand pairs, this function falls back to calling `op(lObj, rObj)`.

# Examples
At eight bits of precision, the integer `257` remains exact during addition, while 
`257//1` rounds to `256` before addition:
```jldoctest
julia> setprecision(BigFloat, 8) do
           x, n = BigFloat(-256), BigInt(257)
           ($(accurateApply|>repr)(+, x, n), $(accurateApply|>repr)(+, x, n//1))
       end
(1.0, 0.0)
```
"""
function accurateApply(op::F, lObj::T, rObj::S
                       ) where {F<:Union{typeof(+), typeof(-), typeof(*)}, T<:Real, S<:Real}
    if ((T <: Rational && S <: AbstractFloat) || (S <: Rational && T <: AbstractFloat)) &&
       promote_type(T, S) === BigFloat
        op(accurateConvert(BigFloat, lObj), accurateConvert(BigFloat, rObj))
    else
        op(lObj, rObj)
    end
end
#> Use `BigInt` to keep integer operands exact until MPFR rounds the arithmetic result. 
#> With the default exponent range and rounding mode, `BigFloat(257; precision=8)` 
#> rounds to 256. Even 256 bits of precision cannot prevent overflow when MPFR's 
#> maximum exponent is too small. With an upper bound of 8 on MPFR exponents, 
#> converting 257 to BigFloat overflows, yet adding 257 to BigFloat(-255) gives 2.
function accurateApply(::typeof(+), lObj::BigFloat, rObj::BuiltinInteger)
    iszero(rObj) ? BigFloat(lObj) : lObj + BigInt(rObj)
end

accurateApply(::typeof(+), lObj::BuiltinInteger, rObj::BigFloat) =
accurateApply(+, rObj, lObj)

function accurateApply(::typeof(-), lObj::BigFloat, rObj::BuiltinInteger)
    iszero(rObj) ? BigFloat(lObj) : lObj - BigInt(rObj)
end

function accurateApply(::typeof(-), lObj::BuiltinInteger, rObj::BigFloat)
    iszero(lObj) && (return -rObj)
    #> On cancellation, `BigInt(-1) - BigFloat(-1)` can give -0.0 under `RoundNearest`
    lObj == rObj ? rObj - rObj : BigInt(lObj) - rObj
end

function accurateApply(::typeof(*), lObj::BigFloat, rObj::BuiltinInteger)
    (rObj isa Bool) ? BigFloat(lObj * rObj) : lObj * BigInt(rObj)
end

accurateApply(::typeof(*), lObj::BuiltinInteger, rObj::BigFloat) =
accurateApply(*, rObj, lObj)


"""
    genComplex(::Val{B}, x::T1, y::T2) where {B, T1<:Real, T2<:Real} -> Complex

Construct a `Complex{T}` with real component `x` and imaginary component `y`.

With `B=true`, the component type is `T = promote_type(T1, T2)`. When `T` is `BigFloat`, 
each existing `BigFloat` component retains its stored precision and each integer or 
rational component is rounded once from its exact value to the working precision.

With `B=false`, this function returns `Complex{Union{T1, T2}}(x, y)` to preserve both 
component types.

# Examples
```jldoctest
julia> setprecision(BigFloat, 8) do
           x = BigFloat(2)
           q = 258//257
           z = $(genComplex|>repr)(Val(true), x, q)
           w = $(genComplex|>repr)(Val(false), x, q)
           (imag(z) == 1, imag(w) === q)
       end
(true, true)
```
"""
function genComplex(::Val{B}, x::T1, y::T2) where {B, T1<:Real, T2<:Real}
    if !(B::Bool)
        Complex{Union{T1, T2}}(x, y)
    elseif promote_type(T1, T2) === BigFloat
        #> Rounding the numerator and denominator separately can change the quotient
        Complex(accurateConvert(BigFloat, x), accurateConvert(BigFloat, y))
    else
        Complex(x, y)
    end
end


"""
    adaptAdd(num1::Union{Complex, Real}, num2::Union{Complex, Real}, 
             canonicalNaN::Bool=true) -> Union{Complex, Real}

Return the sum of `num1` and `num2` with adaptive overflow checking. For inputs that can be 
promoted to `$BitTInteger` (or `$(Complex{<:BitTInteger})`), this function will throw an 
`OverflowError` on signed overflow during the addition. For a `BigFloat` and a 
`$BuiltinInteger` input, this function uses the full stored floating-point value and 
the exact integer value, then rounds the sum to the working precision of `BigFloat`. 
Adding integer zero (including `false`) to a `BigFloat` zero preserves the sign of the 
`BigFloat` zero. For a `Real` and a `Complex` input, only the real parts are 
added. When promotion converts a rational component to `BigFloat`, the component is 
rounded once from its exact value before addition. For other types of inputs, this 
function falls back to calling `+(num1, num2)`.

# Reproducibility
Under the assumption that the inputs (e.g., standard numeric types in Julia such as 
`Float64`) follow the IEEE 754 standard (round to nearest, ties to even; gradual underflow) 
and use Julia's default 
[MPFR setting](https://docs.julialang.org/en/v1/base/numbers/#BigFloats-and-BigInts), the 
result of this function is reproducible across hardware platforms for inputs of the same 
concrete types and stored values. When `canonicalNaN=true`, each NaN component (via 
`isnan`) of the returned value is canonicalized to have the same bit pattern across 
hardware platforms as well. When `canonicalNaN=false`, such canonicalization is excluded 
from the reproducibility guarantee. Subsequent computations that depend on these bit 
patterns may therefore produce platform-dependent results. For user-defined numeric types, 
reproducibility of this function additionally depends on their arithmetic and conversion 
implementations.

!!! note "Promotion of complex components"
    If a `Complex` input has a nonconcrete component type, the result retains the 
    individual types of the computed parts; otherwise, the parts are promoted. An 
    unchanged imaginary component can still be rounded during promotion. In particular, 
    a rational component promoted to `BigFloat` is rounded once from its exact value.

# Examples
```jldoctest
julia> $(adaptAdd|>repr)(0xff, 0x01)
0x00

julia> signbit(imag( $(adaptAdd|>repr)(1.0, complex(2.0, -0.0)) ))
true

julia> $(adaptAdd|>repr)(typemax(Int8), Int8(1))
ERROR: OverflowError: 127 + 1 overflowed for type Int8
[...]
```
"""
function adaptAdd(num1::Complex{T1}, num2::Complex{T2}, canonicalNaN::Bool=true
                  ) where {T1<:Real, T2<:Real}
    x12 = adaptAdd(real(num1), real(num2), false)
    y12 = adaptAdd(imag(num1), imag(num2), false)
    res = genComplex(Val(isconcretetype(T1) && isconcretetype(T2)), x12, y12)
    canonicalNaN ? canonicalizeNaN(res) : res
end

function adaptAdd(num1::T1, num2::T2, canonicalNaN::Bool=true) where {T1<:Real, T2<:Real}
    res = if T1 <: BitTInteger && T2 <: BitTInteger && promote_type(T1, T2) <: BitSInteger
        Base.Checked.checked_add(num1, num2)
    else
        accurateApply(+, num1, num2)
    end
    canonicalNaN ? canonicalizeNaN(res) : res
end

function adaptAdd(num1::BigFloat, num2::BitTInteger, canonicalNaN::Bool=true)
    res = accurateApply(+, num1, num2)
    canonicalNaN ? canonicalizeNaN(res) : res
end

adaptAdd(num1::BitTInteger, num2::BigFloat, canonicalNaN::Bool=true) = 
adaptAdd(num2, num1, canonicalNaN)

function adaptAdd(num1::Real, num2::Complex{T}, canonicalNaN::Bool=true) where {T<:Real}
    x12 = adaptAdd(num1, real(num2), false)
    res = genComplex(Val(isconcretetype(T)), x12, imag(num2))
    canonicalNaN ? canonicalizeNaN(res) : res
end

adaptAdd(num1::Complex, num2::Real, canonicalNaN::Bool=true) = 
adaptAdd(num2, num1, canonicalNaN)


const CONSTVAR!!strongZeroDocURL = "https://docs.julialang.org/en/v1/manual/mathematical-"*
                                   "operations/#Arithmetic-operations-with-Bool-values"

"""
    adaptMul(num1::Union{Complex, Real}, num2::Union{Complex, Real}, 
             canonicalNaN::Bool=true) -> Union{Complex, Real}

Return the product of `num1` and `num2` with adaptive overflow checking. For `Complex` 
inputs `a + b*im` and `c + d*im`, this function computes `a*c - b*d` and `a*d + b*c` with 
separate scalar operations. When the inputs can be promoted to `$BitTInteger` (or 
`$(Complex{<:BitTInteger})`), it will throw an `OverflowError` if any intermediate signed 
operation overflows. For a complex input with a nonconcrete component type, the result 
retains the individual types of the computed parts. Otherwise the parts are promoted.

For a `BigFloat` and a `$BuiltinInteger` input, this function uses the full stored 
floating-point value and the exact integer value, then rounds the product to the working 
precision of `BigFloat`. Multiplication by `false` returns a signed zero 
even for `Inf` or `NaN`, following Julia's [strong-zero rule]($CONSTVAR!!strongZeroDocURL).

When promotion converts a rational component to `BigFloat` for a scalar operation or 
during construction of the result, the component is rounded once from its exact value. 
For other types of inputs, this function falls back to calling `*(num1, num2)`.

# Reproducibility
For identical built-in input types and stored values, reproducibility assumes IEEE 754 
arithmetic (round to nearest, ties to even; gradual underflow) and the default MPFR 
settings. Each floating-point product, sum and difference in complex multiplication 
rounds separately without fused multiply-add operations. NaN bit patterns are covered 
for reproducibility only when `canonicalNaN=true`. For user-defined types, reproducibility 
also depends on their arithmetic and conversion implementations.

# Examples
```jldoctest
julia> setprecision(BigFloat, 8) do
           x = BigFloat(1025; precision=64)
           y = $(adaptMul|>repr)(x, true)
           (y == 1024, precision(y))
       end
(true, 8)

julia> (iszero($(adaptMul|>repr)(BigFloat(Inf), false)),
        isnan($(adaptMul|>repr)(BigFloat(Inf), Int8(0))))
(true, true)

julia> ($(adaptMul|>repr)($(adaptMul|>repr)(0.0, Inf), false),
        $(adaptMul|>repr)(-NaN, false))
(0.0, -0.0)

julia> $(adaptMul|>repr)(Complex{Int8}(13, 3), Complex{Int8}(10, 1))
ERROR: OverflowError: 13 * 10 overflowed for type Int8
[...]
```
"""
function adaptMul(num1::Complex{T1}, num2::Complex{T2}, canonicalNaN::Bool=true
                  ) where {T1<:Real, T2<:Real}
    x1, y1 = reim(num1)
    x2, y2 = reim(num2)
    x12, y12 = adaptMul(x1, x2, false), adaptMul(y1, y2, false)

    x = if promote_type(typeof(x12), typeof(y12)) <: BitSInteger
        Base.Checked.checked_sub(x12, y12)
    else
        accurateApply(-, x12, y12)
    end
    y = adaptAdd(adaptMul(x1, y2, false), adaptMul(y1, x2, false), false)

    res = genComplex(Val(isconcretetype(T1) && isconcretetype(T2)), x, y)
    canonicalNaN ? canonicalizeNaN(res) : res
end

function adaptMul(num1::T1, num2::T2, canonicalNaN::Bool=true) where {T1<:Real, T2<:Real}
    res = if T1 <: BitTInteger && T2 <: BitTInteger && promote_type(T1, T2) <: BitSInteger
        Base.Checked.checked_mul(num1, num2)
    else
        accurateApply(*, num1, num2)
    end
    canonicalNaN ? canonicalizeNaN(res) : res
end

function adaptMul(num1::BigFloat, num2::BitTInteger, canonicalNaN::Bool=true)
    res = accurateApply(*, num1, num2)
    canonicalNaN ? canonicalizeNaN(res) : res
end

adaptMul(num1::BitTInteger, num2::BigFloat, canonicalNaN::Bool=true) = 
adaptMul(num2, num1, canonicalNaN)

function adaptMul(num1::Real, num2::Complex{T}, canonicalNaN::Bool=true) where {T<:Real}
    x12 = adaptMul(num1, real(num2), false)
    y12 = adaptMul(num1, imag(num2), false)
    res = genComplex(Val(isconcretetype(T)), x12, y12)
    canonicalNaN ? canonicalizeNaN(res) : res
end

adaptMul(num1::Complex, num2::Real, canonicalNaN::Bool=true) = 
adaptMul(num2, num1, canonicalNaN)


"""
    adaptNeg(num::Union{Complex, Real}) -> Union{Complex, Real}

Negate `num`, throwing an `OverflowError` when negating the minimum value of a fixed-width 
signed integer. For a `Complex` input, this overflow check applies to all its components, 
even when the declared component type is nonconcrete (in which case the result retains the 
individual types of the negated parts). For an input with `BigFloat` components, this 
function preserves the stored precision of each component.
"""
function adaptNeg(num::T) where {T<:RealOrComplex}
    if T <: BitSInteger
        Base.Checked.checked_neg(num)
    elseif T <: Complex && 
           let C=real(T); (C <: Union{BigFloat, BitTInteger} || !isconcretetype(C)) end
        x, y = adaptNeg(real(num)), adaptNeg(imag(num))
        genComplex(Val((isconcretetype∘real)(T)), x, y)
    else #>> Fallback for general real and complex negation
        -num
    end
end

function adaptNeg(num::BigFloat)
    p = precision(num)
    if p == precision(BigFloat)
        -num
    else
        setprecision(BigFloat, p) do
            -num
        end
    end
end


"""
    adaptConj(num::Union{Complex, Real}) -> Union{Complex, Real}

Return the conjugate of `num`. Negating a fixed-width signed integer imaginary part 
throws an `OverflowError` on overflow. A `BigFloat` imaginary part retains its stored 
precision. Both rules also apply when the declared component type of `num` is nonconcrete.
"""
function adaptConj(num::T) where {T<:RealOrComplex}
    if T <: Complex && 
       let C=real(T); (C <: Union{BigFloat, BitTInteger} || !isconcretetype(C)) end
        x, y = real(num), adaptNeg(imag(num))
        genComplex(Val((isconcretetype∘real)(T)), x, y)
    else
        conj(num)
    end
end


"""
    condNeg(num::Union{Complex, Real}, flag::Bool) -> Union{Complex, Real}

Return `num` unchanged when `flag` is `false`; otherwise negate it. This function preserves 
the stored precision of each `BigFloat` component and throws an `OverflowError` if negating 
a fixed-width signed integer would overflow.
"""
function condNeg(num::T, flag::Bool) where {T<:RealOrComplex}
    if T <: ComplexBitTInteger && (isconcretetype∘real)(T) && !(T <: Complex{Bool})
        Complex(condNeg(real(num), flag), condNeg(imag(num), flag))
    else
        flag ? adaptNeg(num) : num
    end
end

function condNeg(num::T, flag::Bool) where {T<:BitSInteger}
    mask = -T(flag) #> `0` (no bits) if `flag` is `false`, and `-1` (all bits) otherwise
    res, hasOverflow = Base.Checked.sub_with_overflow(xor(num, mask), mask)
    #> The subtraction overflows only when the negation does (under `num=typemin(T)`)
    hasOverflow ? adaptNeg(num) : res #> `adaptNeg` reports the `OverflowError`
end

function condNeg(num::BitUInteger, flag::Bool)
    ifelse(flag, -num, num)
end


"""
    checkEqual(num1::Real, num2::Real) -> Bool

Return `true` if two real numbers have equal numerical values. Specifically, they are 
compared at their respective stored precisions with no tolerance. Thus, lowering the 
working precision of `BigFloat` does not change the result for existing inputs. Moreover, 
two signed zeros are considered equal. Infinities (`Inf`, `-Inf`) are considered equal only 
if they have the same sign. A NaN input always makes this function return `false`.

# Reproducibility
Under the assumption that the inputs (e.g., standard numeric types in Julia such as 
`Float64`) follow the IEEE 754 standard (round to nearest, ties to even; gradual underflow) 
and use Julia's default 
[MPFR setting](https://docs.julialang.org/en/v1/base/numbers/#BigFloats-and-BigInts), the 
result of this function is reproducible across hardware platforms for inputs of the same 
concrete types and stored values.

# Examples
```jldoctest
julia> let x = BigFloat(1025; precision=64)
           setprecision(BigFloat, 8) do
               ($(checkEqual|>repr)(x, 1024//1), $(checkEqual|>repr)(x, 1025//1))
           end
       end
(false, true)

julia> ($(checkEqual|>repr)(-0.0, 0.0), $(checkEqual|>repr)(NaN, NaN),
        $(checkEqual|>repr)(Inf, 1//0))
(true, false, true)
```
"""
function checkEqual(num1::BigFloat, num2::Rational{<:Union{BitSInteger, BitUInteger}})
    n, d = numerator(num2), denominator(num2)

     isone(d) && (return ( num1 == n ))
    iszero(d) && (return ( isinf(num1) && signbit(num1) == signbit(n) ))

    if ispow2(d) #> Exploit the binary representation of a finite floating-point number
        #> A reduced fraction with denominator greater than one is finite and nonzero
        (iszero(num1) || !isfinite(num1)) && (return false)
        k = (UInt8∘trailing_zeros)(d) #> `2^k == d` where `1 <= k <= 127`

        scaled = if precision(num1) <= precision(BigFloat)
            ldexp(num1, k)
        else
            setprecision(()->ldexp(num1, k), BigFloat, precision(num1))
        end #> Compute `scaled = num1 * 2^k`

        #> Assuming `num1` is within the current MPFR exponent range, a positive 
        #> shift cannot underflow. On overflow, directed rounding can return the 
        #> largest finite magnitude with the sign of `num1`. Check that the exponent 
        #> increased by `k` even when `scaled` is finite.
        if isinf(scaled) || exponent(scaled) != exponent(num1) + k
            return (iszero∘cmp)(num1, num2)
        end

        scaled == n
    else
        false
    end
end

function checkEqual(num1::AbstractFloat, num2::Rational)
    if num2 isa Rational{Bool} #> Widen `0//1`, `1//1` or `1//0` exactly
        checkEqual(num1, Rational{Int}(num2))
    elseif num1 isa BigFloat || num2 isa Rational{BigInt}
        (iszero∘cmp)(num1, num2)
    else
        num1 == num2
    end
end

checkEqual(q::Rational, num1::AbstractFloat) = checkEqual(num1, q)

checkEqual(num1::Real, num2::Real) = (num1 == num2)


"""
    checkNeg(num1::Union{Complex, Real}, num2::Union{Complex, Real}) -> Bool

Return `true` if the corresponding real and imaginary parts of `num1` and `num2` are 
additive inverses. A zero sum caused by fixed-width integer wraparound gives `false`. 
Infinite components must have opposite signs. A NaN component always gives `false`.

# Reproducibility
For identical built-in input types and stored values, reproducibility assumes IEEE 754 
arithmetic (round to nearest, ties to even; gradual underflow) and default MPFR settings.

# Examples
```jldoctest
julia> ($(checkNeg|>repr)(0xff, 0x01), $(checkNeg|>repr)(typemin(Int8), 0x80))
(false, true)

julia> $(checkNeg|>repr)(complex(1, 2), complex(-1, -2))
true
```
"""
function checkNeg(num1::T1, num2::T2) where {T1<:Real, T2<:Real}
    if T1 <: IntegerOrRational && T2 <: IntegerOrRational
        #> `Rational` instances always have unique reduced representations
        sameDen = denominator(num1) == denominator(num2)
        n1, n2 = numerator(num1), numerator(num2)
        #> Evaluating both comparisons eagerly for fixed-width integers is more efficient
        if n1 isa BitTInteger && n2 isa BitTInteger
            sameDen & checkNeg(n1, n2)
        else
            sameDen && checkNeg(n1, n2)
        end
    elseif T1 === T2
        num1 == -num2
    else
        a, b = promote(num1, num2)
        a == num1 && b == num2 && checkNeg(a, b)
    end
end

function checkNeg(num1::Integer, num2::Integer)
    sign1, sign2 = signbit(num1), signbit(num2)
    if sign1 == sign2
        iszero(num1) & iszero(num2)
    else
        n, p = sign1 ? (num1, num2) : (num2, num1)
        (n isa BitSInteger ? -unsigned(n) : abs(n)) == p
    end
end

function checkNeg(num1::T, num2::T) where {T<:BitTInteger}
    if T <: BitSInteger
        #> The only false zero from signed wraparound comes from both inputs at typemin(T)
        iszero(num1 + num2) & (num1 != typemin(T))
    else
        iszero(num1 | num2)
    end
end

checkNeg(num1::AbstractFloat, num2::Union{AbstractFloat, Integer, Rational}) = 
checkEqual(adaptNeg(num1), num2)

checkNeg(num1::Union{Integer, Rational}, num2::AbstractFloat) = checkNeg(num2, num1)

function checkNeg(num1::Complex, num2::Complex)
    checkNeg(real(num1), real(num2)) && checkNeg(imag(num1), imag(num2))
end
#> Evaluate both component tests eagerly when they are inexpensive
function checkNeg(num1::ComplexBitTInteger, num2::ComplexBitTInteger)
    checkNeg(real(num1), real(num2)) & checkNeg(imag(num1), imag(num2))
end

function checkNeg(num1::Real, num2::Complex)
    isreal(num2) && checkNeg(num1, real(num2))
end
checkNeg(num1::Complex, num2::Real) = checkNeg(num2, num1)


"""
    checkConj(num1::Union{Complex, Real}, num2::Union{Complex, Real}) -> Bool

Return `true` if the real parts of `num1` and `num2` are equal and the imaginary parts are 
opposites (i.e., additive inverses). Components are compared at their stored 
precisions without a tolerance. Signed zeros are treated as equal, and a NaN component 
always leads to `false`.

# Reproducibility
For identical built-in input types and stored values, reproducibility assumes IEEE 754 
arithmetic (round to nearest, ties to even; gradual underflow) and default MPFR settings.

# Examples
```jldoctest
julia> $(checkConj|>repr)(complex(1, 2), complex(1.0, -2.0))
true

julia> $(checkConj|>repr)(complex(0x00, 0xff), complex(0x00, 0x01))
false
```
"""
function checkConj(num1::Complex{T}, num2::Complex{T}) where {T<:BitTInteger}
    same = real(num1) == real(num2)
    if isconcretetype(T) #> Eager evaluation for a shared machine-integer type
        same &  checkNeg(imag(num1), imag(num2))
    else
        same && checkNeg(imag(num1), imag(num2))
    end
end

function checkConj(num1::Complex, num2::Complex)
    checkEqual(real(num1), real(num2)) && checkNeg(imag(num1), imag(num2))
end

function checkConj(num1::Real, num2::Complex)
    isreal(num2) && checkEqual(num1, real(num2))
end

checkConj(num1::Complex, num2::Real) = checkConj(num2, num1)

checkConj(num1::Real, num2::Real) = checkEqual(num1, num2)


#> Set the stored precision of a `RealOrComplex` based on `BigFloat` to the working 
#> precision of `BigFloat`.
adaptWorkingPrecision(x::FloatOrComplex) = x

adaptWorkingPrecision(x::BigFloat) = BigFloat(x)

function adaptWorkingPrecision(c::Complex{BigFloat})
    x, y = reim(c)
    Complex(BigFloat(x), BigFloat(y))
end


#>-- Reference(s) --<#
#> [DOI] 10.1002/zamm.19740540106 (Improved Kahan--Babuska algorithm proposed by Neumaier)
function neumaierStep(x1::T, x2::T) where {T<:AbstractFloat}
    #> Compensate only the addition of the rounded operands
    x1, x2 = adaptWorkingPrecision(x1), adaptWorkingPrecision(x2)
    total = x1 + x2
    hi, lo = ifelse(abs(x1) < abs(x2), (x2, x1), (x1, x2))
    (total, (hi - total) + lo)
end

function neumaierStep(x1::FloatOrComplex{T}, x2::Complex{T}) where {T<:AbstractFloat}
    rTotal, rResidue = neumaierStep(real(x1), real(x2))
    iTotal, iResidue = if x1 isa AbstractFloat
        (adaptWorkingPrecision∘imag)(x2), zero(T)
    else
        neumaierStep(imag(x1), imag(x2))
    end
    (Complex(rTotal, iTotal), Complex(rResidue, iResidue))
end

neumaierStep(x1::Complex{T}, x2::T) where {T<:AbstractFloat} = neumaierStep(x2, x1)


function neumaierAdd(total::C, val::C, residue::C=zero(C)) where {C<:FloatOrComplex}
    total, localResidue = neumaierStep(total, val)
    (total, adaptWorkingPrecision(residue) + localResidue)
end

neumaierAdd(total::C, val::C, residue::C=zero(C)) where {C<:RealOrComplex} = 
(adaptAdd(total, val), residue)


#> Conclude a Neumaier summation by combining the accumulated residue with the naive sum. 
#> A zero residue leaves a signed zero intact. A nonfinite residue is discarded so an 
#> overflow of the naive sum retains its sign. For instance, 
#> `neumaierSum([1e308, 1e308]) == 1e308 + 1e308 == Inf`. Finally, if the result is NaN, it 
#> is canonicalized.
function finishNeumaierSum(naiveSum::T, sumResidue::T) where {T<:AbstractFloat}
    T <: BigFloat && iszero(sumResidue) && (return canonicalizeNaN(naiveSum))

    nSum, sRes = adaptWorkingPrecision(naiveSum), adaptWorkingPrecision(sumResidue)
    isSkipped = iszero(sRes) | !isfinite(sRes)
    res = canonicalizeNaN(nSum)
    #> Only consider residue contribution when the naive sum is not NaN
    ifelse(isnan(res), res, ifelse(isSkipped, nSum, nSum + sRes))
end


finishNeumaierSum(naiveSum::C, sumResidue::C) where {C<:Complex{<:AbstractFloat}} = 
Complex(finishNeumaierSum( real(naiveSum), real(sumResidue) ), 
        finishNeumaierSum( imag(naiveSum), imag(sumResidue) ))

#> Fallback method for other types: skip reduction when the residue is zero
function finishNeumaierSum(naiveSum::C, sumResidue::C) where {C<:RealOrComplex}
    iszero(sumResidue) ? naiveSum : adaptAdd(naiveSum, sumResidue)
end


#> Convert each mapped term to the accumulation type first, preserving a lone stored value
function neumaierSum(mapper::F, ::Type{T}, iterable::S
                     ) where {F<:AbstractCallable, T<:RealOrComplex, S}
    eleT = T <: Real ? T : typeintersect(T, Complex)
    if !(isconcretetype(eleT) && (isconcretetype∘real)(eleT) &&
         T <: RealOrComplex{real(eleT)}) || real(eleT) <: IntegerOrRational{Bool}
        throw(ArgumentError("The Neumaier sum based on `T = $T` is not well-defined."))
    end

    if Base.IteratorSize(S) isa Base.IsInfinite
        throw(ArgumentError("`iterable` must not be an infinite iterator."))
    end

    firstStep = iterate(iterable)
    isnothing(firstStep) && (return zero(eleT)) #> Early exit for an empty `iterable`

    item, state = firstStep
    naiveSum = accurateConvert(eleT, mapper(item))::eleT
    sumResidue = zero(eleT)

    nextStep = iterate(iterable, state)
    while !isnothing(nextStep)
        item, state = nextStep
        mappedValue = accurateConvert(eleT, mapper(item))::eleT
        naiveSum, sumResidue = neumaierAdd(naiveSum, mappedValue, sumResidue)
        nextStep = iterate(iterable, state)
    end

    finishNeumaierSum(naiveSum, sumResidue)
end

neumaierSum(::Type{T}, iterable) where {T<:RealOrComplex} = 
neumaierSum(Base.identity, T, iterable)

neumaierSum(arr::AbstractArray{T}) where {T<:RealOrComplex} = 
neumaierSum(T, arr)


#>-- Reference(s) --<#
#> [DOI] 10.48550/arXiv.1904.09481
"""
    evalMagnitude(c::Union{Complex, Real}, allowNaN::Bool=true) -> AbstractFloat

Return the absolute value (i.e., magnitude) of `c`. For a real `c`, the result type is 
`float(typeof(c))`. For complex `c = x + y*im`, the result type is 
`promote_type(float( typeof(x) ), float( typeof(y) ))`. When the result type is `BigFloat`, 
each rational input component is rounded once from its exact value at the working precision.

For fixed-width floating-point components, this function uses an 
[unfused error-mitigated method](https://doi.org/10.48550/arXiv.1904.09481). For a 
`BigFloat` result, each component is rounded to the working precision of `BigFloat` before 
computing the magnitude at that precision. For standard numeric types with identical stored 
values that follow the IEEE 754 standard (round to nearest, ties to even; gradual 
underflow) and use the same MPFR settings, the result is bitwise reproducible across 
platforms except for NaNs.

When `allowNaN=true`, NaN inputs propagate to the result unless another component is 
infinite (verified by `isinf`), in which case positive infinity is returned. 
When `allowNaN=false`, any NaN component raises an `ArgumentError`.

!!! info "Rounding of the result"
    Although this function is designed to have bitwise reproducibility for non-NaN results, 
    it does not guarantee correct rounding for all possible complex inputs (given their 
    specific rounding mode).

    For finite `Complex{BigFloat}` inputs, the result is the correctly rounded magnitude of 
    the components after rounding each to the working precision.

    For finite `c::Complex{T}` inputs with a concrete `T<:$IEEE754Float`, assuming they 
    follow the IEEE 754 standard (round to nearest, ties to even; gradual underflow) with 
    no fused operations, the result is faithfully rounded if the exact magnitude is at most 
    `floatmax(T)`. In this range, the absolute error is strictly less than one ULP of the 
    exact magnitude (including for subnormal results). When the exact magnitude is slightly 
    above `floatmax(T)`, the result is either `floatmax(T)` or `T(Inf)`, and the choice can 
    differ from the correctly rounded magnitude.
"""
function evalMagnitude(c::Complex, allowNaN::Bool=true)
    x, y = reim(c)
    if !allowNaN && (isnan(x) | isnan(y))
        throw(ArgumentError("`c=$c` cannot have any NaN component."))
    end

    #> Mixed components must use the same floating-point promotion on either axis
    if !(x isa Float16) && typeof(x) === typeof(y) && iszero(y)
        return evalMagnitude(x, true)
    end

    evalHypotenuse(x, y)
end


function evalHypotenuse(x1::T1, x2::T2) where {T1<:Real, T2<:Real}
    T = promote_type(float(T1), float(T2))
    if !(isconcretetype(T) && T <: AbstractFloat)
        throw(ArgumentError("`promote_type(float(T1), float(T2))` should return a "*
                            "concrete subtype of `AbstractFloat`."))
    end
    evalHypotenuse(accurateConvert(T, x1), accurateConvert(T, x2))
end

#> Internal function to perform accurate evaluation of a hypotenuse
evalHypotenuse(x::BigFloat, y::BigFloat) =
hypot(adaptWorkingPrecision(x), adaptWorkingPrecision(y))

function evalHypotenuse(x::Float16, y::Float16)
    (isinf(x) | isinf(y)) && (return Inf16) #> Early `Inf` exit to comply with IEEE-754
    xW, yW = Float32(x), Float32(y)
    (Float16∘directEvalHypotenuse)(xW, yW)
end

function evalHypotenuse(x::T, y::T) where {T<:AbstractFloat}
    x, y = abs(x), abs(y)
    x, y = ifelse(x<y, (y, x), (x, y)) #> Ensure `x >= y` unless either is `NaN`

    #> Rounding up a cutoff (rhs in the condition) can make it equal to `y` even when its 
    #> exact value is less than `y`. Replacing `<=` with `<` can resolve this issue.
    (y < x * sqrt( eps(T) / T(2) )) && (return x)

    if x <= sqrt(floatmax(T)/T(2)) && y >= sqrt(floatmin(T))
        #> Exclude `NaN` and `Inf` inputs; inline calling needs `directEvalHypotenuse(x, y)`
        correctHypotError(x, y, directEvalHypotenuse(x, y))
    else
        evalHypotenuseCore(x, y)
    end
end

function evalHypotenuseCore(x::T, y::T) where {T<:AbstractFloat}
    (isinf(x) | isinf(y)) && (return T(Inf)) #> Early exit 1 to comply with IEEE-754
    isnan( x) && (return x)                  #> Early exit 2
    isnan( y) && (return y)                  #> Early exit 3
    iszero(y) && (return x)                  #> Early exit 4

    scale = eps(T) * sqrt(floatmin(T))
    sInv = inv(scale)
    factor, refactor = ifelse(x > sqrt(floatmax(T)/T(2)), (scale, sInv), (sInv, scale))
    x *= factor
    y *= factor
    correctHypotError(x, y, directEvalHypotenuse(x, y)) * refactor
end

directEvalHypotenuse(x::T, y::T) where {T<:AbstractFloat} = sqrt(x*x + y*y)

#> Correct the estimate `h > 0` for ordered, nonnegative components `x >= y`
function correctHypotError(x::T, y::T, h::T=directEvalHypotenuse(x, y)
                           ) where {T<:AbstractFloat}
    delta1 = h - y
    correction1 = x*(2delta1 - x) + (delta1 - 2(x-y))*delta1
    delta2 = h - x
    correction2 = 2delta2*(x - 2y) + (4delta2 - y)*y + delta2*delta2
    h - ifelse(h <= 2y, correction1, correction2) / (2h)
end

#> Thread safety for `BigFloat` assumes that the global working precision and rounding mode 
#> remain unchanged during computations that rely on them. For concurrent computations 
#> requiring different settings, the user should use the dynamically scoped `do`-block 
#> forms of `setprecision` and `setrounding` (Julia 1.13+).
function evalMagnitude(c::AbstractFloat, allowNaN::Bool=true)
    !allowNaN && isnan(c) && throw(ArgumentError("`c=$c` cannot be NaN."))
    if c isa BigFloat
        if signbit(c)
            #> Negation rounds `c` to the working precision of `BigFloat`. Extra rounding 
            #> before negation is needed only when reducing precision under a `mode` 
            #> that changes direction on negation.
            mode = rounding(BigFloat)
            if mode === RoundUp || mode === RoundDown
                p = precision(BigFloat)
                precision(c) > p && (return -BigFloat(c, mode; precision=p))
            end
            -c
        else
            adaptWorkingPrecision(c)
        end
    else
        abs(c)
    end
end

evalMagnitude(c::Real, allowNaN::Bool=true) = 
evalMagnitude(accurateConvert(AbstractFloat, c), allowNaN)


"""
    extendType(::Type{C}, ::Type{T}) where {C<:SignedReal, T<:SignedReal} -> Type

    extendType(::Type{C}, ::Type{Complex{T}}) where {C<:SignedReal, T<:SignedReal} -> 
    Type

Return `promote_type(C, T)` if both types are floating-point or both are exact, and 
`T` otherwise. For a complex input type, apply this rule to the component type and 
return the corresponding complex type. Both `C` and `T` must be concrete.

For built-in signed integer and rational types (including `BigInt` and 
`Rational{BigInt}`) and fixed-width floating-point types (`Float16`, `Float32`, 
and `Float64`), the returned type can losslessly represent every finite value of `T`. Using 
the returned `BigFloat` to convert values may round them at the working precision.

# Examples
```jldoctest
julia> $(extendType|>repr)(Int, Float64)
Float64

julia> $(extendType|>repr)(Int16, Complex{Rational{Int8}})
Complex{Rational{Int16}}

julia> $(extendType|>repr)(Float64, Rational{Int16})
Rational{Int16}
```
"""
function extendType(::Type{C}, ::Type{T}) where {C<:SignedReal, T<:SignedReal}
    checkConcreteType(C, :C, explicitError=true)
    checkConcreteType(T, :T, explicitError=true)
    if (C <: AbstractFloat) == (T <: AbstractFloat)
        promote_type(C, T)
    else
        T
    end
end

extendType(::Type{C}, ::Type{Complex{T}}) where {C<:SignedReal, T<:SignedReal} = 
(complex∘extendType)(C, T)


#> Spread bits in `word` onto a `UInt128`: ...00abcdef -> ......00000a0b0c0d0e0f
function spreadBits(::Type{UInt128}, word::Unsigned)
    nBit = 8*sizeof(word)
    maxBits = 4*sizeof(UInt128)
    if nBit > maxBits
        throw(DomainError(nBit, "The bit width of `word` must not exceed $maxBits."))
    end
    bits = UInt128(word)
    bits = (bits | (bits << 32)) & 0x00000000ffffffff00000000ffffffff
    bits = (bits | (bits << 16)) & 0x0000ffff0000ffff0000ffff0000ffff
    bits = (bits | (bits <<  8)) & 0x00ff00ff00ff00ff00ff00ff00ff00ff
    bits = (bits | (bits <<  4)) & 0x0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f
    bits = (bits | (bits <<  2)) & 0x33333333333333333333333333333333
           (bits | (bits <<  1)) & 0x55555555555555555555555555555555
end

#> (...abcd, ...ijkl) -> ......aibjckdl
function interleaveBits(::Type{UInt128}, oddWord::Unsigned, evenWord::Unsigned)
    (spreadBits(UInt128, oddWord) << 1) | spreadBits(UInt128, evenWord)
end


#> Compute the dyadic-rational representation of `c`, `m/2^k`, with the smallest 
#> nonnegative `k`, and return `(m, k)`. If `k > 0`, at least one component of `m` is odd. 
#> `Float64` represents all instances of `IEEE754Float` exactly.
function computeDyadicParts(c::RealOrComplex{<:IEEE754Float})
    function splitComponent(x::IEEE754Float)
        iszero(x) && (return (Int64(0), 0))
        f, e = (frexp∘Float64)(x)
        n = (Int64∘ldexp)(f, precision(Float64))
        t = trailing_zeros(n)
        n >> t, e - precision(Float64) + t
    end

    x, y = reim(c) #> Must first get `x` and `y` to ensure type inference
    a, i = splitComponent(x)
    b, j = splitComponent(y)
    k = max(0, -i, -j)
    i = iszero(a) ? 0 : i + k
    j = iszero(b) ? 0 : j + k

    #> Bound each magnitude by `typemax(Int64)` so even the sum of two products 
    #> with `Int64` components fits in `Int128`. Use `BigInt` for larger numerators.
    if i < (leading_zeros∘abs)(a) && j < (leading_zeros∘abs)(b)
        return ((c isa Real ? a << i : complex(a << i, b << j)), unsigned(k))
    end
    (c isa Real ? big(a) << i : complex(big(a) << i, big(b) << j)), unsigned(k)
end


#> Return the map `z -> z * m / 2^k` with an exact result in `Complex{T}`. For real `m` 
#> and `k > 0`, `m` is odd, so divisibility can be tested before multiplying. For complex 
#> `m`, combine the products first to allow cancellation between fractional terms.
function genDyadicMultiplier(::Type{T}, m::RealOrComplex{<:Signed}, 
                             k::UInt) where {T<:Signed}
    function mulDyadicRational(z::Complex{<:Signed})
        x, y = reim(m isa Real ? z : widemul(z, m))
        bits = x | y

        hasInexactError = if bits isa BitSInteger
            unit = one(unsigned(bits))
            !iszero(bits & ((unit << k) - unit))
        else
            !iszero(bits) && trailing_zeros(bits) < k
        end

        function throwInexactProdError()
            #> Construct the exact product for the exception
            exactVal = widemul(z, m) // (big(1) << k)
            throw(InexactError(:convert, Complex{T}, exactVal))
        end

        hasInexactError && throwInexactProdError()

        q = complex(x >> k, y >> k)
        Complex{T}(m isa Real ? widemul(q, m) : q)
    end
end


#> A nonzero finite `x` is an integer multiple of 2^getBase2Exponent(x). `exponent` reads 
#> the stored exponent, whereas `frexp(::BigFloat)` rounds to `precision(BigFloat)` first 
#> and may return an exponent that is too large by one.
getBase2Exponent(x::AbstractFloat) = exponent(x) + 1 - precision(x)


#> Return the active exponent range for finite nonzero `BigFloat` values in Julia's 
#> convention. The bounds are independent of precision but may change between calls.
getBigFloatExponentRange() = exponent(nextfloat(big"0.0")):exponent(prevfloat(big"Inf"))


#> Check the exponent range of the `operands` for arithmetic evaluated in `C`. Each 
#> operand in `operands` may be a real or complex number or a vector of such numbers.
#> If `real(C) === BigFloat`, throw a `DomainError` whenever a finite nonzero 
#> `IEEE754Float` or `BigFloat` component falls outside the active MPFR exponent 
#> range. Otherwise, skip the check. Return `nothing` on success.
#> Check all operands together before arithmetic or mutation to avoid repeated 
#> queries of the exponent bounds and partial updates on validation failure. The 
#> exponent range must remain unchanged throughout the operation.
function checkOperandRange(::Type{C}, 
                           operands::Vararg{Union{RealOrComplex, AbstractVector}, N}
                           ) where {C<:RealOrComplex, N}
    real(C) === BigFloat || return
    all(xs -> real(eltype(xs)) <: IntegerOrRational, operands) && return
    lo, hi = extrema(getBigFloatExponentRange())

    #> `Float64` covers the other IEEE formats, including subnormals
    coversIEEE = lo <= exponent(nextfloat(0.0)) && hi >= exponent(floatmax(Float64))
    #> Specialize the check on each operand type, even in a mixed scalar/vector pair
    foreach(operands) do xs
        S = real(eltype(xs))
        (S <: IntegerOrRational || (coversIEEE && S <: IEEE754Float)) && return
        for x in xs, y in (x isa Real ? (x,) : reim(x))
            if y isa Union{IEEE754Float, BigFloat} && isfinite(y) && !iszero(y)
                e = exponent(y)
                #> Report the exponent to avoid formatting an out-of-range BigFloat
                lo <= e <= hi || throw(DomainError(e, "Exponent outside [$lo, $hi]."))
            end
        end
    end
end


#> Return the representation of operand `x` for a binary arithmetic operation 
#> evaluated in `C`. The return type is `C`, except that for `BigFloat` arithmetic, 
#> integer components are converted to `BigInt` instead of `BigFloat` to avoid 
#> premature rounding. In this case, the other operand must supply the `BigFloat` 
#> components.
#> For `BigFloat` arithmetic, built-in floating-point components are preserved 
#> exactly, whereas rational components are rounded to the working precision.
#> Set `checkRange` to `false` only if `checkOperandRange` has already validated 
#> the operands under the same MPFR exponent range.
function prepareOperand(::Type{C}, x::RealOrComplex{S}, checkRange::Bool=true
                        ) where {C<:RealOrComplex, S<:Real}
    if real(C) === BigFloat
        S <: Integer && return accurateConvert(C <: Real ? BigInt : Complex{BigInt}, x)
        checkRange && checkOperandRange(C, x)
        if S <: IEEE754Float
            #> Keep every IEEE input exact even at a lower working precision
            p = precision(Float64)
            C <: Real && return BigFloat(convert(S, x); precision=p)
            return Complex(BigFloat(real(x); precision=p), BigFloat(imag(x); precision=p))
        end
    end
    accurateConvert(C, x)
end


#> Return the signed integer `x / 2^xpn` for finite nonzero `x` and 
#> `xpn == getBase2Exponent(x)`. For `BigFloat`, `limits` gives the active exponent 
#> range in Julia's convention. The integer itself may exceed that range.
getMantissa(x::IEEE754Float, xpn::Int) = Int64(ldexp(x, -xpn))

function getMantissa(x::AbstractFloat, xpn::Int)
    #> A custom binary format may lack the exponent range for its own significand.
    scaled = ldexp(x, -xpn)
    isfinite(scaled) && ldexp(scaled, xpn) == x ||
        throw(DomainError(x, "Cannot extract the binary significand exactly."))
    BigInt(scaled)
end

function getMantissa(x::BigFloat, xpn::Int, 
                     limits::UnitRange{Int}=getBigFloatExponentRange())
    p = precision(x)
    e = xpn + (p - 1)
    e in limits || throw(DomainError(e, "Exponent outside $limits."))
    #> The scaled integer has exponent `p - 1`. Preserve all stored bits when 
    #> `ldexp` would otherwise round to a lower working precision.
    #> Use a `Clong` shift so `ldexp` scales directly on 64-bit Windows too. 
    #> Materializing the power of two separately can overflow for tiny inputs.
    if p - 1 in limits && typemin(Clong) <= -xpn <= typemax(Clong)
        shift = Clong(-xpn)
        toInteger = ()->BigInt(ldexp(x, shift))
        return p > precision(BigFloat) ? setprecision(toInteger, BigFloat, p) : toInteger()
    end

    #> A change between successive truncations identifies a set bit. Accumulate 
    #> full words before extending the integer and stop at the last set bit.
    m, word = zero(BigInt), zero(UInt)
    prev = big"0.0"
    for k in 1:p
        curr = BigFloat(x, RoundToZero; precision=k)
        word = (word << 1) | (curr != prev)
        if curr == x
            m = ((m << mod1(k, 8sizeof(UInt))) + word) << (p - k)
            break
        elseif iszero(k % (8sizeof(UInt)))
            m = (m << 8sizeof(UInt)) + word
            word = zero(UInt)
        end
        prev = curr
    end
    signbit(x) ? -m : m
end


#> Test whether `convert(R, f(x))` over all `x` in `arr` sums to zero exactly. `f` must be 
#> pure. The converted values must be finite. Any rounding by `f` or by conversion to 
#> `R` precedes the test. For `R === BigFloat`, `limits` must give the active exponent 
#> range throughout the call. Return a `Bool` and leave `arr` unchanged.
function isSumZero(f::F, ::Type{R}, arr::AbstractArray
                   ) where {F<:AbstractCallable, R<:Union{ Signed, Rational{<:Signed} }}
    total = zero(getExactSumType(R))
    for item in arr
        total += convert(R, f(item))
    end
    iszero(total)
end

function isSumZero(f::F, ::Type{R}, arr::AbstractArray
                   ) where {F<:AbstractCallable, R<:IEEE754Float}
    lo, hi = typemax(Int), typemin(Int)
    for item in arr
        x = convert(R, f(item))
        iszero(x) && continue
        xpn = getBase2Exponent(x)
        lo, hi = min(lo, xpn), max(hi, xpn)
    end
    lo > hi && (return true) #> `arr` is empty or every mapped value is zero

    #> `bins[begin+k]` holds a partial sum in units of `2^(lo + 8k)`. With at most 53 bits 
    #> per mantissa, a shift of at most 7, and fewer than `2^63` terms, it is below `2^123`.
    bins = zeros(Int128, ((hi - lo) >> 3) + 1)
    for item in arr
        x = convert(R, f(item))
        iszero(x) && continue
        xpn = getBase2Exponent(x)
        offset = xpn - lo
        bins[begin+(offset >> 3)] += (Int128(getMantissa(x, xpn)) << (offset & 7))
    end

    #> Carry from finer to coarser bins. All remaining bins are multiples of the next 
    #> unit, so any unmatched lower bit rules out cancellation.
    carry = zero(Int128)
    for bin in bins
        iszero(carry & 0xff) || (return false)
        carry = (carry >> 8) + bin
    end
    iszero(carry)
end

#> Sorting accommodates arbitrary exponent gaps in `BigFloat` and custom binary formats.
function isSumZero(f::F, ::Type{R}, arr::AbstractArray,
                   limits::Union{Nothing, UnitRange{Int}}=
                       R === BigFloat ? getBigFloatExponentRange() : nothing
                   ) where {F<:AbstractCallable, R<:AbstractFloat}
    terms = Tuple{Int, BigInt}[]
    for item in arr
        x = convert(R, f(item))
        iszero(x) && continue
        xpn = getBase2Exponent(x)
        m = isnothing(limits) ? getMantissa(x, xpn) : getMantissa(x, xpn, limits)
        push!(terms, (xpn, m))
    end
    sort!(terms, by=first)

    #> Every remaining term is a multiple of 2^xpn, so any unmatched lower bit rules out 
    #> cancellation. Rescaling `total` avoids an integer spanning the full exponent gap.
    total = zero(BigInt)
    prev = 0 #> The scale is immaterial when the running total is zero
    for (xpn, m) in terms
        if xpn > prev && !iszero(total)
            gap = unsigned(xpn) - unsigned(prev)
            trailing_zeros(total) < gap && (return false)
            total >>= gap
        end
        total += m
        prev = xpn
    end
    iszero(total)
end

isSumZero(arr::AbstractArray{T}) where {T<:SignedReal} = isSumZero(identity, T, arr)


#> Represent the square of a finite nonzero value as m * 4^e without squaring in 
#> the input type. A BigFloat significand may itself exceed the MPFR exponent range.
function splitSquare(x::AbstractFloat)
    e = getBase2Exponent(x)
    e, BigInt(getMantissa(x, e))^2
end

splitSquare(x::Integer) = (0, BigInt(x)^2)


#> Return the sign of a sum of signed multiples of powers of four. Carry from fine 
#> to coarse scales, retaining whether any discarded low bit was set. Arithmetic 
#> right shifts round down, so the discarded fraction is always in [0, 1), even 
#> for a negative partial sum. Never allocate an integer spanning an exponent gap.
function compareSquares!(terms::Vector{Tuple{Int, BigInt}})
    sort!(terms, by=first)
    prev, total = first(terms)
    remainder = false
    for i in 2:length(terms)
        e, m = terms[begin+i-1]
        if e != prev && !iszero(total)
            gap = unsigned(e) - unsigned(prev)
            bits = Int(min(2 * widen(gap), ndigits(total, base=2)))
            remainder |= trailing_zeros(total) < bits
            total >>= bits
        end
        total += m
        prev = e
    end
    iszero(total) ? Int(remainder) : (signbit(total) ? -1 : 1)
end


#> Compare the sum of squares of the stored components with the squared tolerance. 
#> Clear rational denominators before comparing the remaining binary scales.
function compareExactNorm(cs, t::Real)
    scale = t isa Rational ? BigInt(denominator(t))^2 : one(BigInt)
    e, m = splitSquare(t isa Rational ? numerator(t) : t)
    terms = Tuple{Int, BigInt}[]
    if real(eltype(cs)) <: Rational
        total = zero(Rational{BigInt})
        for c in cs, x in reim(c)
            total += Rational{BigInt}(x)^2
        end
        push!(terms, (0, numerator(total) * scale))
        m *= denominator(total)
    else
        for c in cs, x in reim(c)
            iszero(x) && continue
            k, n = splitSquare(x)
            push!(terms, (k, isone(scale) ? n : n * scale))
        end
    end
    push!(terms, (e, -m))
    compareSquares!(terms)
end


#> Compare the Euclidean norm of finite complex coefficients with a nonnegative 
#> tolerance. Return -1, 0 or 1. Both graph edges and operator checks use the same 
#> comparison, including ties. Convert other real tolerances to floating point once.
function compareCoeffNorm(cs, t::Real)
    iszero(t) && return Int(!all(iszero, cs))
    isinf(t) && return -1
    T = real(eltype(cs))
    if T <: IEEE754Float && (t isa IEEE754Float || (t isa BitTInteger && t <= 0x1p53))
        limit = Float64(t)
        if length(cs) == 1
            x, y = reim(first(cs))
            iszero(y) && return cmp(abs(Float64(x)), limit)
            iszero(x) && return cmp(abs(Float64(y)), limit)
        end

        #> Enclose every square and addition with adjacent floats. Overlapping 
        #> bounds, including underflow and overflow, require the exact comparison.
        lo = hi = 0.0
        for c in cs, x in reim(c)
            iszero(x) && continue
            q = Float64(x)^2
            lo = prevfloat(lo + prevfloat(q))
            hi = nextfloat(hi + nextfloat(q))
        end
        lo > nextfloat(limit^2) && return 1
        hi < prevfloat(limit^2) && return -1
    elseif T <: BitSInteger && sizeof(T) <= 8 && t isa BitTInteger &&
           sizeof(t) <= 8 && length(cs) == 1
        #> Two squared Int64 components and a squared UInt64 each fit in UInt128
        x, y = reim(first(cs))
        return cmp(UInt128(Int128(x)^2) + UInt128(Int128(y)^2), UInt128(t)^2)
    elseif !(t isa Union{IntegerOrRational, AbstractFloat})
        return compareCoeffNorm(cs, float(t)::AbstractFloat)
    end
    compareExactNorm(cs, t)
end
