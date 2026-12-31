export SignedReal

abstract type LinearOperator <: Any end
abstract type DiscreteOperator <: LinearOperator end

abstract type StructuredType <: Any end

const BitUInteger = Union{UInt8, UInt16, UInt32, UInt64, UInt128}

const BitSInteger = Union{Int8, Int16, Int32, Int64, Int128}

const BitTInteger = Union{BitSInteger, BitUInteger, Bool} #> Bit-type integer

const BuiltinInteger = Union{BitTInteger, BigInt}

const IEEE754Float = Union{Float16, Float32, Float64}

#> Enumerate the component types. A bound such as Rational{<:BitSInteger} also admits 
#> Rational{Union{Int8, Int16}}, whose numerator and denominator can differ in type.
const CONSTVAR!!signedRealTypes = (Int8, Int16, Int32, Int64, Int128, 
                                   Rational{Int8}, Rational{Int16}, Rational{Int32}, 
                                   Rational{Int64}, Rational{Int128}, 
                                   Float16, Float32, Float64)

"""
    SignedReal

The supported real component types of Pauli coefficients are `Int8`, `Int16`, `Int32`, 
`Int64`, `Int128`, the five corresponding `Rational` types, and `Float16`, `Float32` and 
`Float64`. A [`PauliSum`](@ref) with core data type `T` stores coefficients of type 
`Complex{T}`. Its core data type must be a concrete subtype of `SignedReal`.

Arbitrary-precision numbers and user-defined numeric types are excluded. Convert such 
coefficients explicitly to a supported type before constructing an operator.

# Examples
```jldoctest
julia> (Rational{Int128} <: SignedReal, Float32 <: SignedReal, BigInt <: SignedReal)
(true, true, false)
```
"""
const SignedReal = Union{CONSTVAR!!signedRealTypes...}

const ComplexSignedReal = Union{map(complex, CONSTVAR!!signedRealTypes)...}

const SRealOrComplex = Union{SignedReal, ComplexSignedReal}

#> A coefficient map can also return a fixed-width unsigned or Boolean value for 
#> immediate conversion to the requested signed storage type.
const BitReal = Union{SignedReal, BitTInteger, Rational{Bool}, Rational{UInt8}, 
                      Rational{UInt16}, Rational{UInt32}, Rational{UInt64}, 
                      Rational{UInt128}}

const IntegerOrRational{T<:Integer} = Union{T, Rational{T}}

const RealOrComplex{RN<:Real} = Union{RN, Complex{RN}}

const FloatOrComplex{FN<:AbstractFloat} = RealOrComplex{FN}

const SameTypePair{T} = Pair{T, T}

const MissingOr{T} = Union{Missing, T}

const NonEmptyTuple{T, M} = Tuple{T, Vararg{T, M}}

const AbstractCallable = Union{Function, Type}

const Interface = Union{AbstractCallable, Module}


#> Necessary to avoid reconstruction of `Complex{<:BitSInteger}` on every runtime evaluation
const ComplexBitSInteger{T<:BitSInteger} = Complex{T}
const ComplexBitTInteger{T<:BitTInteger} = Complex{T}

#> Pre-declared functions for forward referencing in docstrings <#
function toAdjoint end #> From Operations.jl


#> Functions that manipulate types and handle data-structure promotion
"""
    accurateConvert(::Type{T}, num) where {T} -> T

Convert `num` to the target type `T` using `convert(T, num)` except in the cases described 
below, where specialized rules are applied.

When converting a `Rational` to `BigFloat`, round the exact quotient once to the 
working precision using the current rounding mode, even if the numerator exceeds 
the active MPFR exponent range. Converting a `BigFloat` to `BigFloat` preserves its 
stored precision. For a real input and target type `AbstractFloat`, apply these rules with 
`float(typeof(num))` as the target type.

For a target type `Complex{S}`, convert each component to `S` using the above rules. 
A real input supplies a zero imaginary part. When converting a `Complex` to a real type, 
convert only its real part if its imaginary part is zero.

When `num` is a `Memory` and the target type is `Memory{S}`, return `num` itself if 
`num isa Memory{S}`. Otherwise, allocate a new `Memory{S}` of the same length and convert 
each element to `S` using the above rules.

# Examples
```jldoctest
julia> setprecision(BigFloat, 8) do
           z = Complex{Real}(BigFloat(1025; precision=64), 258//257)
           w = $(accurateConvert|>repr)(Complex{BigFloat}, z)
           (real(w) == 1025, precision(real(w)), imag(w) == 1, precision(imag(w)))
       end
(true, 64, true, 8)

julia> let src = Memory{Int}([1, 2])
           $(accurateConvert|>repr)(Memory{Int}, src) === src
       end
true
```
"""
function accurateConvert(::Type{BigFloat}, num::Rational)
    n, d = numerator(num), big(denominator(num))

    #> The numerator of an infinity need not fit the active MPFR exponent range
    iszero(d) && (return BigFloat(signbit(n) ? -Inf : Inf))

    #> Keep both integers exact so only the quotient is rounded
    bits = ndigits(n, base=2)
    x = BigFloat(n; precision=bits)
    if iszero(n) || (isfinite(x) && !iszero(x) && exponent(x) == bits - 1)
        return x / d
    end

    #> Fallback: execution gets here only if `x` above is not exactly `n`. That needs 
    #> a narrowed MPFR exponent range `[emin, emax]`; Julia's default is the widest. 
    #> MPFR writes `n` as `m * 2^bits` with `1/2 <= |m| < 1` and can store it only if 
    #> `emin <= bits <= emax`.
    #> If `bits > emax`, `n` is too large: the conversion overflows, and `x` is 
    #> infinite or the largest finite value, depending on the rounding mode.
    #> If `bits < emin`, `n` is too small: the conversion underflows, and `x` is 
    #> zero or the smallest nonzero value.
    #> Either way `x/d` would be wrong, although `n/d` itself may be in range, so 
    #> the quotient is computed with integers and converted to `BigFloat` only once.

    #> `q` is the floor of the exact quotient `|n| * 2^shift / d`; a negative `shift` 
    #> scales `d` instead of `n`. `shift` is chosen so that `2^(p+1) <= q < 2^(p+3)` 
    #> for `p = precision(BigFloat)`: `q` has `p + 2` or `p + 3` bits, so always at 
    #> least two more than the `p` bits of the result.
    shift = precision(BigFloat) + 2 + ndigits(d, base=2) - bits
    q, r = divrem(abs(big(n)) << max(shift, 0), d << max(-shift, 0))

    #> Sticky bit: if `r != 0`, the exact quotient lies strictly between `q` and 
    #> `q + 1`, and `q | 1` is the odd one of the two. With at least two spare bits, 
    #> every `p`-bit value and every midpoint is an even integer on this scale, so 
    #> none equals `q | 1` or separates it from the exact quotient: both round alike 
    #> in every rounding mode. If `r == 0`, `q` is exact and stays unchanged.
    digits = string(q | !iszero(r), base=2)

    #> `"$digits@$e"` in base 2 means `digits * 2^e` (`e` in decimal). MPFR rounds 
    #> that value once, at the current precision and rounding mode, and checks the 
    #> exponent range on the result only; `BigFloat(q)` could itself be out of range.
    parse(BigFloat, string(signbit(n) ? "-" : "", digits, "@", -shift), base=2)
end

function accurateConvert(::Type{Complex{T}}, num::Complex) where {T<:Real}
    x, y = reim(num)
    Complex{T}(accurateConvert(T, x), accurateConvert(T, y))
end

accurateConvert(::Type{Complex{T}}, num::Real) where {T<:Real} = 
Complex{T}(accurateConvert(T, num))

function accurateConvert(::Type{T}, num::Complex) where {T<:Real}
    isreal(num) ? accurateConvert(T, real(num)) : convert(T, num)
end

accurateConvert(::Type{T}, num) where {T} = convert(T, num)

accurateConvert(::Type{AbstractFloat}, num::T) where {T<:Real} = 
accurateConvert(float(T), num)

function accurateConvert(::Type{Memory{T}}, src::Memory) where {T}
    src isa Memory{T} ? src : genMemory(T, src)
end


#> Accumulator types that hold the sum of up to `typemax(Int)` values without overflow
getExactSumType(::Type{<:Union{Int8, Int16, Int32, Int64}}) = Int128

getExactSumType(::Type{<:Signed}) = BigInt

getExactSumType(::Type{<:Union{Signed, Rational{<:Signed}}}) = Rational{BigInt}
