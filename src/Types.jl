export SignedReal

abstract type LinearOperator <: Any end
abstract type DiscreteOperator <: LinearOperator end

abstract type StructuredType <: Any end

"""
    SignedReal

The (type) union of `AbstractFloat`, `Signed`, and `Rational{<:Signed}`. It is a type 
alias for the real-number types whose instances are closed under negation (`x -> -x`). 
Hence, `Bool`, `Unsigned`, and `Rational{<:Unsigned}` are excluded.

!!! info
    The default printing format of `SignedReal` (controlled by Julia) is not the text 
    literal of its name:
    ```jldoctest
    julia> SignedReal
    Union{AbstractFloat, Signed, Rational{<:Signed}}
    ```
"""
const SignedReal = Union{AbstractFloat, Signed, Rational{<:Signed}}

const IntegerOrRational{T<:Integer} = Union{T, Rational{T}}

const RealOrComplex{RN<:Real} = Union{RN, Complex{RN}}

const SRealOrComplex{SR<:SignedReal} = Union{SR, Complex{SR}}

const FloatOrComplex{FN<:AbstractFloat} = SRealOrComplex{FN}

const BitUInteger = Union{UInt8, UInt16, UInt32, UInt64, UInt128}

const BitSInteger = Union{Int8, Int16, Int32, Int64, Int128}

const BitTInteger = Union{BitSInteger, BitUInteger, Bool} #> Bit-type integer

const BuiltinInteger = Union{BitTInteger, BigInt}

const IEEE754Float = Union{Float16, Float32, Float64}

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
    #> The exponents at the two finite limits are independent of significand 
    #> precision. Reuse only zero and infinity, never the bounds themselves.
    lo = exponent(nextfloat(big"0.0"))
    hi = exponent(prevfloat(big"Inf"))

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