export scale!, checkCommute, checkAntiCom, checkAdjoint, evalCommute, evalAntiCom

public add, combine, sub, mul, toAdjoint

const PStrCoeffPair{T<:SignedReal} = Union{Pair{PauliStr, T}, PauliTerm{T}}


#> Core data-type promotion of binary operations on `PauliStrOrSum` and `PStrCoeffPair`.
#>> Only right-associative signatures for value/type involved methods are defined
promoteCoreType(::PauliStr, ::Type{T}) where {T<:SignedReal} = T

promoteCoreType(::PauliSum{T1}, ::Type{T2}) where {T1<:SignedReal, T2<:SignedReal} = 
promote_type(T1, T2)

promoteCoreType(op::PauliStrOrSum, val::SRealOrComplex) = 
promoteCoreType(op, (real∘typeof)(val))

promoteCoreType(op::PauliStrOrSum, pair::PStrCoeffPair) = promoteCoreType(op, pair.second)

#>> `promoteCoreType(::PauliStr, ::PauliStr)` is left out to avoid inconsistency between 
#>> `promoteCoreType(::PauliSum, promoteCoreType(::PauliStr, ::PauliStr))` and 
#>> `promoteCoreType(::PauliStr, promoteCoreType(::PauliSum, ::PauliStr))`.
promoteCoreType(::PauliSum{T1}, ::PauliSum{T2}) where {T1<:SignedReal, T2<:SignedReal} = 
promote_type(T1, T2)

promoteCoreType(::PauliStr, ::PauliSum{T}) where {T<:SignedReal} = T

promoteCoreType(::PauliSum{T}, ::PauliStr) where {T<:SignedReal} = T

#> Must match with the implementation of `promoteCoreType` for docstring interpolation:
#> "`$getCTPromoterStr(symT1, symT2)`", where `symT1` and `symT2` are the `Symbol` for the 
#> core data type (variable) which must subtype `SignedReal`.
function getCTPromoterStr(symT1::Symbol, symT2::Symbol)
    string(promote_type, '(', symT1, ", ", symT2, ')')
end


"""
    add(::Type{T}, str1::PauliStr, str2::PauliStr, simplification::Bool=true
        ) where {T<:SignedReal} -> 
    PauliSum{T}

    add(str1::PauliStr, str2::PauliStr, simplification::Bool=true) -> PauliSum{Int}

    str1 + str2 -> PauliSum{Int}

Add two `PauliStr`, returning their sum as a [`PauliSum`](@ref). When `T` is unspecified 
(in the case of the second signature), it defaults to `Int`; `T` is subject to the same 
restriction as in the `PauliSum` constructor. If `simplification=true`, the same 
simplification procedure used by the `PauliSum` constructor (when the same-named argument 
is set to `true`) is applied to the result. Neither input is mutated, and the result does 
not reference any data in either input. Using the binary operator `+` is equivalent to 
invoking the second method signature (with the default value of `simplification`).
"""
add(::Type{T}, str1::PauliStr, str2::PauliStr, simplification::Bool=true
    ) where {T<:SignedReal} = 
PauliSum(T, [str1, str2], simplification)

add(str1::PauliStr, str2::PauliStr, simplification::Bool=true) = 
add(Int, str1, str2, simplification)

"""
    add(::Type{T}, h1::PauliSum{T1}, h2::PauliSum{T2}, simplification::Bool=true
        ) where {T<:SignedReal, T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{T}

    add(h1::PauliSum{T1}, h2::PauliSum{T2}, simplification::Bool=true
        ) where {T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{$(getCTPromoterStr(:T1, :T2))}

    h1 + h2 -> PauliSum

Add two `PauliSum`, returning their sum with the coefficient type automatically promoted. 
If `simplification=true`, the same simplification procedure used by the `PauliSum` 
constructor (when the same-named argument is set to `true`) is applied to the result. The 
result does not reference any data in either `h1` or `h2`.

!!! info
    For the first method signature where `T` specifies the core type of the returned 
    `PauliSum`, phase absorption and term merging use the precision of 
    `$(extendType|>repr)(T, complex( $(getCTPromoterStr(:T1, :T2)) ))`. The resulting 
    coefficients are then converted to `Complex{T}`.
"""
function add(::Type{T}, h1::PauliSum, h2::PauliSum, simplification::Bool=true
             ) where {T<:SignedReal}
    checkCoreDataTypeForPauliSum(T)
    #> Convert each input directly to the accumulation type. A narrower intermediate 
    #> promotion can discard a difference that is representable at this precision.
    C = extendType(T, complex( promoteCoreType(h1, h2) ))
    coeffs = MemoryChain{C}(h1.coeff, h2.coeff)
    PauliSum(T, MemoryChain(h1.str, h2.str), coeffs, simplification)
end

add(h1::PauliSum, h2::PauliSum, simplification::Bool=true) = 
add(promoteCoreType(h1, h2), h1, h2, simplification)

"""
    add(::Type{T}, h::PauliSum{T1}, term::Pair{PauliStr, <:Union{Complex{T2}, T2}}, 
        simplification::Bool=true) where {T<:SignedReal, T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{T}

    add(h::PauliSum{T1}, term::Pair{PauliStr, <:Union{Complex{T2}, T2}}, 
        simplification::Bool=true) where {T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{$(getCTPromoterStr(:T1, :T2))}

Add a coefficient-carrying `term` (e.g., as returned by [`indexTerm`](@ref)) to `h`, 
returning the sum with the coefficient type automatically promoted. The added string is 
`term.first`, whose phase is absorbed into its associated coefficient `term.second` by the 
`PauliSum` constructor. If `simplification=true`, the same simplification procedure used by 
the `PauliSum` constructor (when the same-named argument is set to `true`) is 
applied to the result. The result does not reference any data in either `h` or `term`.

!!! info
    For the first method signature where `T` specifies the core type of the returned 
    `PauliSum`, phase absorption and term merging use the precision of 
    `$(extendType|>repr)(T, complex( $(getCTPromoterStr(:T1, :T2)) ))`. The resulting 
    coefficients are then converted to `Complex{T}`.
"""
function add(::Type{T}, h::PauliSum, term::PStrCoeffPair, simplification::Bool=true
             ) where {T<:SignedReal}
    checkCoreDataTypeForPauliSum(T)
    strs = MemoryChain(h.str, genMemory(term.first))
    C = extendType(T, complex( promoteCoreType(h, term) ))
    coeffs = MemoryChain{C}(h.coeff, genMemory(term.second))
    PauliSum(T, strs, coeffs, simplification)
end

add(h::PauliSum, term::PStrCoeffPair, simplification::Bool=true) = 
add(promoteCoreType(h, term), h, term, simplification)

"""
    add(::Type{T}, h::PauliSum{T1}, s::PauliStr, simplification::Bool=true
        ) where {T<:SignedReal, T1<:SignedReal} -> 
    PauliSum{T}

    add(h::PauliSum{T1}, s::PauliStr, simplification::Bool=true) where {T1<:SignedReal} -> 
    PauliSum{T1}

    h + s -> PauliSum
    s + h -> PauliSum

Add a single `PauliStr` to `h`, i.e., shorthand for 
`add(T, h, s=>one(T1), simplification)` (with `T` set to `T1` in the second signature): 
`s` is appended as a new term with its phase folded into the associated coefficient, and 
takes no part in the precision level at which the coefficients of equal strings are 
merged. If `simplification=true`, the same simplification procedure used by the `PauliSum` 
constructor (when the same-named argument is set to `true`) is applied to the result. The 
result does not reference any data in either `h` or `s`.
"""
function add(::Type{T}, h::PauliSum{T1}, s::PauliStr, simplification::Bool=true
             ) where {T<:SignedReal, T1<:SignedReal}
    checkCoreDataTypeForPauliSum(T) #> First ensure that `T` is a valid core data type
    add(T, h, s=>one(T1), simplification)
end

add(h::PauliSum{T}, s::PauliStr, simplification::Bool=true) where {T<:SignedReal} = 
add(T, h, s, simplification)

Base.:+(t1::PauliStr, t2::PauliSum) = add(t2, t1)
Base.:+(t1::PauliStrOrSum, t2::PauliStrOrSum) = add(t1, t2)


"""
    combine(::Type{T}, terms::AbstractVector{<:$PauliStrOrSum}, simplification::Bool=true
            ) where {T<:SignedReal} -> 
    PauliSum{T}

    combine(terms::AbstractVector{<:$PauliStrOrSum}, simplification::Bool=true) -> PauliSum

    t1 + t2 + t3 + ts... -> PauliSum

Sum over all the `PauliStr` or `PauliSum` in `terms` and return the result as a `PauliSum`. 
All the `PauliStr` (paired with their associated coefficients) extracted from `terms` are 
concatenated and then merged once by the `PauliSum` constructor, to which `simplification` 
is forwarded as the same-named argument. A chained summation of three or more terms 
connected by operator `+` without manual intermediate associations (e.g., `t1 + t2 + t3`) 
falls back to calling the second method with all the terms encapsulated into the argument 
`terms` and `simplification=true`.

!!! info
    In the first method, `T` specifies the core type of the returned `PauliSum`. The 
    coefficients are converted directly to `$(extendType|>repr)(T, Complex{C})` for 
    phase absorption and term merging, as in [`$(add|>repr)`](@ref). The resulting 
    coefficients are then converted to `Complex{T}`. If `eltype(terms)` admits a single 
    concrete type `PauliSum{C}`, that type determines `C`. Otherwise, `C` is obtained by 
    promoting the core types of the `PauliSum` instances in `terms` at runtime. Bare 
    `PauliStr` instances do not participate in this promotion. If neither `eltype(terms)` 
    nor the elements of `terms` determine `C`, the first method uses `C = T`.
    The second method uses `T = C` when `C` can be determined, defaults to `Int` for a 
    nonempty collection of bare strings otherwise, and throws an `ArgumentError` for 
    an empty collection with no inferrable core type.

This function also provides a third method signature:

    combine(f::F, ::Type{T}, terms::AbstractVector{<:$PauliStrOrSum}, 
            simplification::Bool=true; passStoredStr::Bool=false
            ) where {F<:$AbstractCallable, T<:SignedReal} -> 
    PauliSum{T}

where `f` is a callable object that transforms the coefficient associated with each 
`PauliStr` embedded in `terms` to a new one. It must have the following method signature:

    f(strCoeffPair::Pair{PauliStr, <:Complex{<:SignedReal}}) -> T1

where `T1` must be convertible to `Complex{T}` through `Base.convert`. For every `term` in 
`terms`, if `term isa PauliStr`, `term` is associated with `one(Complex{T})` to form a 
`strCoeffPair`; else (i.e., `term isa PauliSum`) `term.str[i]::PauliStr` is associated with 
`term.coeff[i]` to form a `strCoeffPair` at each possible value of `i`. Specifically, when 
`passStoredStr=true`, `strCoeffPair.first` directly references each such `PauliStr` (i.e., 
no data copying) and `strCoeffPair.second` references its associated coefficient. When 
`passStoredStr=false` (by default), `strCoeffPair.first` instead references a fresh copy of 
each such `PauliStr` with the copy's phase absorbed into the associated coefficient 
(expressed as the same data type). Phase absorption can therefore overflow in the 
stored coefficient type before `f` is called. With `passStoredStr=true`, any phase on 
the stored string is absorbed after applying `f`. 

Furthermore, this method uses `Complex{T}` for both conversion of each `f(strCoeffPair)` 
and subsequent merging. For instance, two equal strings with coefficients `0.5` can merge 
to give an integer in `combine(Int, terms)`, whereas `combine(last, Int, terms)` throws an 
`InexactError`. A rational coefficient component converted to `BigFloat` is rounded once 
from its exact value.

# Examples
```jldoctest
julia> let s1=pauli"XXIX", s2=pauli"XIXX", f=(scPair->abs(scPair.second))
           Paulimorphic.combine(f, Float64, [1.5s1, -2s2]) == 1.5s1 + 2s2
       end
true

julia> f = (scPair->conj(scPair.second));

julia> Paulimorphic.combine(f, Int, [pauli"iZ"]) == -1im * pauli"Z"
true

julia> Paulimorphic.combine(f, Int, [pauli"iZ"], passStoredStr=true) == 1im * pauli"Z"
true
```

!!! info
    For the first two methods, permuting `terms` leaves the returned `PauliSum` unchanged.
    The same holds for the third method if `f` leaves `terms` and `strCoeffPair.first` 
    unchanged and returns the same coefficient for a given `strCoeffPair` regardless of 
    the order in which `f` receives the pairs.

    For all three methods, the returned `PauliSum` owns a copy of each Pauli string.
"""
function combine(f::F, ::Type{T}, terms::AbstractVector{<:PauliStrOrSum}, 
                 simplification::Bool=true; passStoredStr::Bool=false
                 ) where {F<:AbstractCallable, T<:SignedReal}
    checkCoreDataTypeForPauliSum(T)
    isempty(terms) && (return PauliSum(T))
    strs, coeffs = dissectTerms(f, Complex{T}, terms, passStoredStr)
    PauliSum(T, strs, coeffs, simplification)
end


function combine(::Type{T}, terms::AbstractVector{<:PauliStrOrSum}, 
                 simplification::Bool=true) where {T<:SignedReal}
    checkCoreDataTypeForPauliSum(T)
    isempty(terms) && (return PauliSum(T))

    T1 = getCoreDataType(eltype(terms))
    typeStable = isconcretetype(T1)

    if !typeStable && all(x->(x isa PauliStr), terms)
        return PauliSum(T, genMemory(PauliStr, terms), one(T), simplification)
    end

    #> The coefficients are concatenated following the core data-type promotion rule
    C = typeStable ? T1 : foldr(promoteCoreType, terms, init=Union{})
    extC = extendType(T, Complex{C})
    strs, coeffs = dissectTerms(last, extC, terms, true)
    PauliSum(T, strs, coeffs, simplification)
end

function combine(::Type{T}, terms::AbstractVector{PauliStr}, simplification::Bool=true
                 ) where {T<:SignedReal}
    PauliSum(T, terms, simplification)
end

function combine(terms::AbstractVector{<:PauliStrOrSum}, simplification::Bool=true)
    T = getCoreDataType(eltype(terms))
    finalT = if !isconcretetype(T)
        if isempty(terms)
            throw(ArgumentError("`terms` must be non-empty when `eltype(terms)` does not "*
                                "contain a concrete core type."))
        end

        if all(x->(x isa PauliStr), terms)
            getCoreDataType(PauliStr)
        else
            foldr(promoteCoreType, terms, init=Union{})
        end
    else
        T
    end

    combine(finalT, terms, simplification)
end

Base.:+(t1::T, t2::T, t3::T, ts::T...) where {T<:PauliStrOrSum} = 
combine(T[t1, t2, t3, ts...])

Base.:+(t1::PauliSum, t2::PauliStr, t3::PauliStr, ts::PauliStr...) = 
combine(Union{typeof(t1), PauliStr}[t1, t2, t3, ts...])

function Base.:+(t1::PauliStrOrSum, t2::PauliStrOrSum, t3::PauliStrOrSum, 
                 ts::PauliStrOrSum...)
    containerT = if all(t->(t isa PauliSum), (t1, t2, t3)) && (eltype(ts) <: PauliSum)
        PauliSum
    else
        PauliStrOrSum
    end

    combine(containerT[t1, t2, t3, ts...])
end


"""
    sub(::Type{T}, str1::PauliStr, str2::PauliStr, simplification::Bool=true
        ) where {T<:SignedReal} -> 
    PauliSum{T}

    sub(str1::PauliStr, str2::PauliStr, simplification::Bool=true) -> PauliSum{Int}

    str1 - str2 -> PauliSum{Int}

Subtract `str2` from `str1`, returning their difference as a [`PauliSum`](@ref). When `T` 
is unspecified (in the case of the second signature), it defaults to `Int`; `T` is subject 
to the same restriction as in the `PauliSum` constructor. If `simplification=true`, the 
same simplification procedure used by the `PauliSum` constructor (when the same-named 
argument is set to `true`) is applied to the result. Neither input is mutated, and the 
result does not reference any data in either input. Using the binary operator `-` is 
equivalent to invoking the second method signature (with the default value of 
`simplification`).
"""
function sub(::Type{T}, str1::PauliStr, str2::PauliStr, simplification::Bool=true
             ) where {T<:SignedReal}
    PauliSum(T, [str1, scale!(PauliStr(str2), negRea)], simplification)
end

sub(str1::PauliStr, str2::PauliStr, simplification::Bool=true) = 
sub(Int, str1, str2, simplification)

"""
    sub(::Type{T}, h1::PauliSum{T1}, h2::PauliSum{T2}, simplification::Bool=true
        ) where {T<:SignedReal, T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{T}

    sub(h1::PauliSum{T1}, h2::PauliSum{T2}, simplification::Bool=true
        ) where {T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{$(getCTPromoterStr(:T1, :T2))}

    h1 - h2 -> PauliSum

Subtract `h2` from `h1`, returning their difference with the coefficient type 
automatically promoted. If `simplification=true`, the same simplification procedure used by 
the `PauliSum` constructor (when the same-named argument is set to `true`) is applied to 
the result. The result does not reference any data in either `h1` or `h2`.

!!! info
    For the first method signature where `T` specifies the core type of the returned 
    `PauliSum`, phase absorption and term merging use the precision of 
    `$(extendType|>repr)(T, complex( $(getCTPromoterStr(:T1, :T2)) ))`. The resulting 
    coefficients are then converted to `Complex{T}`.
"""
function sub(::Type{T}, h1::PauliSum, h2::PauliSum, simplification::Bool=true
             ) where {T<:SignedReal}
    checkCoreDataTypeForPauliSum(T)
    strs = vcat(h1.str, h2.str)
    half = @view strs[begin+countStrings(h1):end]
    map!(x->scale!(PauliStr(x), negRea), half)
    C = extendType(T, complex( promoteCoreType(h1, h2) ))
    PauliSum(T, strs, MemoryChain{C}(h1.coeff, h2.coeff), simplification)
end

sub(h1::PauliSum, h2::PauliSum, simplification::Bool=true) = 
sub(promoteCoreType(h1, h2), h1, h2, simplification)


"""
    sub(::Type{T}, h::PauliSum{T1}, term::Pair{PauliStr, <:Union{Complex{T2}, T2}}, 
        simplification::Bool=true) where {T<:SignedReal, T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{T}

    sub(h::PauliSum{T1}, term::Pair{PauliStr, <:Union{Complex{T2}, T2}}, 
        simplification::Bool=true) where {T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{$(getCTPromoterStr(:T1, :T2))}

Subtract a coefficient-carrying `term` (e.g., as returned by [`indexTerm`](@ref)) from 
`h`, returning the difference with the coefficient type automatically promoted. The string 
of `term` is `term.first`, whose phase is absorbed into its associated coefficient 
`term.second` by the `PauliSum` constructor. If `simplification=true`, the same 
simplification procedure used by the `PauliSum` constructor (when the same-named argument 
is set to `true`) is applied to the result. The result does not reference any data in 
either `h` or `term`.

!!! info
    For the first method signature where `T` specifies the core type of the returned 
    `PauliSum`, phase absorption and term merging use the precision of 
    `$(extendType|>repr)(T, complex( $(getCTPromoterStr(:T1, :T2)) ))`. The resulting 
    coefficients are then converted to `Complex{T}`.
"""
function sub(::Type{T}, h::PauliSum, term::PStrCoeffPair, simplification::Bool=true
             ) where {T<:SignedReal}
    add(T, h, scale!(PauliStr(term.first), negRea)=>term.second, simplification)
end

sub(h::PauliSum, term::PStrCoeffPair, simplification::Bool=true) = 
sub(promoteCoreType(h, term), h, term, simplification)

"""
    sub(::Type{T}, h::PauliSum, s::PauliStr, simplification::Bool=true
        ) where {T<:SignedReal} -> 
    PauliSum{T}

    sub(::Type{T}, s::PauliStr, h::PauliSum, simplification::Bool=true
        ) where {T<:SignedReal} -> 
    PauliSum{T}

    sub(h::PauliSum{T}, s::PauliStr, simplification::Bool=true) where {T<:SignedReal} -> 
    PauliSum{T}

    sub(s::PauliStr, h::PauliSum{T}, simplification::Bool=true) where {T<:SignedReal} -> 
    PauliSum{T}

    h - s -> PauliSum
    s - h -> PauliSum

Subtract a single `PauliStr` `s` from `h`, or `h` from `s`, where `s` is treated 
effectively as a term whose associated coefficient is the phase value of `s` 
([`evalPhase(s)`](@ref `evalPhase(::PauliStr)`)). If `simplification=true`, the same 
simplification procedure used by the `PauliSum` constructor (when the same-named argument 
is set to `true`) is applied to the result. The result does not reference any data in 
either `h` or `s`.

!!! info
    For the method signatures where `T` specifies the core type of the returned 
    `PauliSum`, the precision level at which the coefficients of equal strings are 
    merged is determined by `$(extendType|>repr)(T, complex(T1))`, where `T1` is the core 
    data type of `h::PauliSum{T1}`.
"""
function sub(::Type{T}, h::PauliSum{T1}, s::PauliStr, simplification::Bool=true
             ) where {T<:SignedReal, T1<:SignedReal}
    checkCoreDataTypeForPauliSum(T) #> First ensure that `T` is a valid core data type
    sub(T, h, s=>one(T1), simplification)
end

function sub(::Type{T}, s::PauliStr, h::PauliSum{T1}, simplification::Bool=true
             ) where {T<:SignedReal, T1<:SignedReal}
    checkCoreDataTypeForPauliSum(T)
    strs = vcat(s, h.str)
    body = @view strs[begin+1:end]
    map!(x->scale!(PauliStr(x), negRea), body)
    PauliSum(T, strs, MemoryChain((genMemory∘one)(T1), h.coeff), simplification)
end

sub(h::PauliSum{T}, s::PauliStr, simplification::Bool=true) where {T<:SignedReal} = 
sub(T, h, s, simplification)

sub(s::PauliStr, h::PauliSum{T}, simplification::Bool=true) where {T<:SignedReal} = 
sub(T, s, h, simplification)

Base.:-(h::PauliStrOrSum, obj::PauliStrOrSum) = sub(h, obj)


"""
    mul(str::PauliStr, phase::PhaseFactor) -> PauliStr

    str * phase -> PauliStr
    phase * str -> PauliStr

Multiply a `PauliStr` by a `PhaseFactor`, returning a new `PauliStr`. The value of `phase` 
is folded into the result's field `.phase`. The result does not reference any data in `str`.
"""
mul(str::PauliStr, phase::PhaseFactor) = PauliStr(str, str.n, mul(str.phase, phase))

"""
    mul(str1::PauliStr, str2::PauliStr) -> PauliStr

    str1 * str2 -> PauliStr

Multiply two `PauliStr`, returning their product `s3 == str1 * str2` with its associated 
phase folded into `s3.phase`. When `str1` and `str2` explicitly act on different numbers 
of sites (i.e., `str1.n != str2.n`), the string with the smaller site count is temporarily 
promoted per the implicit identity-padding convention (see [`PauliStr`](@ref)), and `s3` 
explicitly acts on the larger site count; in particular, a zero-site operand contributes 
only its phase. Neither input is mutated, and the result does not reference any data in 
either input.
"""
function mul(str1::PauliStr, str2::PauliStr)
    bl1 = iszero(str1.n)
    if bl1 || iszero(str2.n) #> Trivial case: s * I == s, phases combined
        controlStr = bl1 ? str2 : str1
        x3 = controlStr.x
        z3 = controlStr.z
        n3 = controlStr.n
        phase = mul(str1.phase, str2.phase)
        PauliStr(x3, z3, phase, n3)
    else
        x1, x2 = str1.x, str2.x
        z1, z2 = str1.z, str2.z
        n1, n2 = str1.n, str2.n
        len1, len2 = length(z1), length(z2)
        nWord, n3 = n1 < n2 ? (len2, n2) : (len1, n1)
        s3 = PauliStr(n3)
        z3, x3 = s3.z, s3.x
        nY1 = nY2 = nY3 = 0
        nXZ = 0

        @inbounds for w in 1:nWord
            #> Pad shorter string with identities
            z1w = w <= len1 ? z1[begin+w-1] : zero(UInt)
            x1w = w <= len1 ? x1[begin+w-1] : zero(UInt)
            z2w = w <= len2 ? z2[begin+w-1] : zero(UInt)
            x2w = w <= len2 ? x2[begin+w-1] : zero(UInt)

            x3w = x1w ⊻ x2w
            z3w = z1w ⊻ z2w
            x3[begin+w-1] = x3w
            z3[begin+w-1] = z3w
            nY1 += count_ones(z1w & x1w)
            nY2 += count_ones(z2w & x2w)
            nY3 += count_ones(z3w & x3w)
            nXZ += count_ones(x1w & z2w)
        end

        imXpn = (Int(str1.phase) + Int(str2.phase) - 2nXZ - nY1 - nY2 + nY3)
        s3.phase = PhaseFactor(imXpn & 3)
        s3
    end
end

"""
    mul(::Type{T}, str::PauliStr, coeff::Union{T1, Complex{T1}}, simplification::Bool=true
        ) where {T<:SignedReal, T1<:SignedReal} -> 
    PauliSum{T}

    mul(str::PauliStr, coeff::Union{T, Complex{T}}, simplification::Bool=true
        ) where {T<:SignedReal} -> 
    PauliSum{T}

    str * coeff -> PauliSum
    coeff * str -> PauliSum

Multiply a `PauliStr` by a real or complex scalar `coeff`, returning the product 
`str * coeff` (equal to `coeff * str`). Unlike multiplication by a [`PhaseFactor`](@ref), a 
general scalar coefficient may not be stored within a `PauliStr`, so the result is always 
promoted to a [`PauliSum`](@ref). If `simplification=true`, the same simplification 
procedure used by the `PauliSum` constructor (when the same-named argument is set to 
`true`) is applied to the result. The phase of `str` is absorbed at the precision of 
`$(extendType|>repr)(T, Complex{T1})` before conversion to `Complex{T}` when `T` is given. 
The result does not reference any data in `str`.
"""
function mul(::Type{T}, str::PauliStr, coeff::SRealOrComplex, simplification::Bool=true
             ) where {T<:SignedReal}
    checkCoreDataTypeForPauliSum(T)
    PauliSum(T, [str], coeff, simplification)
end

mul(str::PauliStr, coeff::C, simplification::Bool=true) where {C<:SRealOrComplex} = 
mul(real(C), str, coeff, simplification)

"""
    mul(::Type{T}, s::PauliStr, h::PauliSum, simplification::Bool=true
        ) where {T<:SignedReal} -> 
    PauliSum{T}

    mul(::Type{T}, h::PauliSum, s::PauliStr, simplification::Bool=true
        ) where {T<:SignedReal} -> 
    PauliSum{T}

    mul(s::PauliStr, h::PauliSum{T}, simplification::Bool=true) where {T<:SignedReal} -> 
    PauliSum{T}

    mul(h::PauliSum{T}, s::PauliStr, simplification::Bool=true) where {T<:SignedReal} -> 
    PauliSum{T}

    s * h -> PauliSum
    h * s -> PauliSum

Multiply a `PauliStr` with a `PauliSum`, returning their product. Each stored string of `h` 
is multiplied by `s` on the matching side while the coefficients are carried over. If 
`simplification=true`, the same simplification procedure used by the `PauliSum` constructor 
(when the same-named argument is set to `true`) is applied to the result. The result does 
not reference any data in either `s` or `h`.

When `T` is specified, phases are absorbed and equal strings are merged at the precision 
of `$(extendType|>repr)(T, Complex{T1})`, where `T1` is the core type of `h`. The resulting 
coefficients are then converted to `Complex{T}`.
"""
function mul(::Type{T}, s::PauliStr, h::PauliSum, simplification::Bool=true
             ) where {T<:SignedReal}
    checkCoreDataTypeForPauliSum(T)
    newStrs = map(ele->mul(s, ele), h.str)
    PauliSum(T, newStrs, h.coeff, simplification)
end

function mul(::Type{T}, h::PauliSum, s::PauliStr, simplification::Bool=true
             ) where {T<:SignedReal}
    checkCoreDataTypeForPauliSum(T)
    newStrs = map(ele->mul(ele, s), h.str)
    PauliSum(T, newStrs, h.coeff, simplification)
end

mul(s::PauliStr, h::PauliSum{T}, simplification::Bool=true
    ) where {T<:SignedReal} = 
mul(T, s, h, simplification)

mul(h::PauliSum{T}, s::PauliStr, simplification::Bool=true) where {T<:SignedReal} = 
mul(T, h, s, simplification)

"""
    mul(::Type{T}, h1::PauliSum{T1}, h2::PauliSum{T2}, simplification::Bool=true
        ) where {T<:SignedReal, T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{T}

    mul(h1::PauliSum{T1}, h2::PauliSum{T2}, simplification::Bool=true
        ) where {T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{$(getCTPromoterStr(:T1, :T2))}

    h1 * h2 -> PauliSum

Multiply `h1` by `h2`, returning their product. If `simplification=true`, the same 
simplification procedure used by the `PauliSum` constructor (when the same-named argument 
is set to `true`) is applied to the result. The result does not reference any data in 
either `h1` or `h2`.

!!! info
    For the first method signature where `T` specifies the core type of the returned 
    `PauliSum`, coefficient multiplication, phase absorption and term merging use the 
    precision of `$(extendType|>repr)(T, complex( $(getCTPromoterStr(:T1, :T2)) ))`, 
    following the overflow checking policy of `PauliSum`. Only the resulting coefficients 
    are converted to `Complex{T}`.

    If either sum is empty, the product is empty and no input exponents are checked. 
    Otherwise, in `BigFloat` arithmetic, integer and built-in floating-point components 
    enter multiplication exactly. Rational components are rounded to the working 
    precision first. A finite nonzero `Float16`, `Float32`, `Float64` or `BigFloat` input 
    component outside the active MPFR exponent range raises a `DomainError`. Keep the 
    exponent range fixed throughout the call.
"""
function mul(::Type{T}, h1::PauliSum, h2::PauliSum, simplification::Bool=true
             ) where {T<:SignedReal}
    checkCoreDataTypeForPauliSum(T)

    cL, sL = h1.coeff, h1.str
    cR, sR = h2.coeff, h2.str
    m, n = length(cL), length(cR)
    tempC = extendType(T, complex( promoteCoreType(h1, h2) ))

    nProduct = adaptMul(m, n) #> Ensure `nProduct` is representable
    iszero(nProduct) && (return PauliSum(T))
    checkOperandRange(tempC, cL, cR)
    cs = Memory{tempC}(undef, nProduct)
    ss = Memory{PauliStr}(undef, nProduct)
    k = 0
    @inbounds for j in 1:n
        b = prepareOperand(tempC, cR[begin+j-1], false)
        for i in 1:m
            k += 1
            a = prepareOperand(tempC, cL[begin+i-1], false)
            cs[begin+k-1] = adaptMul(a, b)
            ss[begin+k-1] = mul(sL[begin+i-1], sR[begin+j-1])
        end
    end

    PauliSum(T, ss, cs, simplification)
end

mul(h1::PauliSum, h2::PauliSum, simplification::Bool=true) = 
mul(promoteCoreType(h1, h2), h1, h2, simplification)

"""
    mul(::Type{T}, h::PauliSum{T1}, coeff::Union{T2, Complex{T2}}, simplification::Bool=true
        ) where {T<:SignedReal, T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{T}

    mul(h::PauliSum{T1}, coeff::Union{T2, Complex{T2}}, simplification::Bool=true
        ) where {T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{$(getCTPromoterStr(:T1, :T2))}

    h * coeff -> PauliSum
    coeff * h -> PauliSum

Multiply `h` by `coeff` and return a new `PauliSum` in the canonical form. The second 
method determines the core type by promotion. Both methods pass `simplification` to 
the [`PauliSum`](@ref) constructor as the same-named argument.

If all coefficients of `h` remain finite after conversion to the type used for 
multiplication, scaling `h` by zero returns an empty `PauliSum` when 
`simplification=true` and a `PauliSum` retaining each distinct string with a zero 
coefficient when `simplification=false`. If any coefficient of `h` is nonfinite after 
conversion, scaling `h` by zero can produce a `NaN` coefficient. The returned `PauliSum` 
retains any such coefficient regardless of the value of `simplification`. 
When both the input and output core types are signed integers, a finite `Float16`, 
`Float32` or `Float64` multiplier (real or complex) is applied exactly. A fractional 
coefficient after merging raises an `InexactError`. For in-place scaling, see 
[`scale!`](@ref).

!!! info
    For the first method signature where `T` specifies the core type of the returned 
    `PauliSum`, the exact scaling rule above takes precedence. Otherwise, coefficient 
    multiplication, phase absorption and term merging use the precision of 
    `$(extendType|>repr)(T, complex( $(getCTPromoterStr(:T1, :T2)) ))`, following the 
    overflow checking policy of `PauliSum`. Only the resulting coefficients are converted 
    to `Complex{T}`. 
    In `BigFloat` arithmetic, integer and built-in floating-point components enter 
    multiplication exactly. Rational components are rounded to the working precision 
    first. A finite nonzero `Float16`, `Float32`, `Float64` or `BigFloat` input component 
    outside the active MPFR exponent range raises a `DomainError`. Keep the exponent 
    range fixed throughout the call.
"""
function mul(::Type{T}, h::PauliSum, coeff::SRealOrComplex, simplification::Bool=true
             ) where {T<:SignedReal}
    checkCoreDataTypeForPauliSum(T)
    S = real(eltype(h.coeff))
    if T <: Signed && S <: Signed && real(typeof(coeff)) <: IEEE754Float && isfinite(coeff)
        m, k = computeDyadicParts(coeff)
        #> Exact scaling commutes with phase absorption and term merging. A fractional 
        #> product can become integral when combined with another term.
        product = genDyadicMultiplier(T, m, k)
        if proveCanonical(h)
            return PauliSum(product, T, h, simplification)
        end
        merged = PauliSum(BigInt, map(PauliStr, h.str), h.coeff, false)
        return PauliSum(product, T, merged, simplification)
    end
    tempC = extendType(T, complex( promoteCoreType(h, coeff) ))
    checkOperandRange(tempC, coeff, h.coeff)
    #> A real multiplier scales both components independently, even for infinities
    tempCoeff = prepareOperand(coeff isa Real ? real(tempC) : tempC, coeff, false)
    scale(x) = adaptMul(prepareOperand(tempC, x, false), tempCoeff)
    #> A mapped constructor converts each value before merging. Defer narrowing 
    #> when phases or duplicate strings may still change the result.
    if tempC === Complex{T} || proveCanonical(h)
        return PauliSum(scale, T, h, simplification)
    end
    PauliSum(T, map(PauliStr, h.str), map(scale, h.coeff), simplification)
end

mul(h::PauliSum, coeff::SRealOrComplex, simplification::Bool=true) = 
mul(promoteCoreType(h, coeff), h, coeff, simplification)

"""
    mul(::Type{T}, h::PauliSum, phase::PhaseFactor, simplification::Bool=true
        ) where {T<:SignedReal} -> 
    PauliSum{T}

    mul(h::PauliSum{T}, phase::PhaseFactor, simplification::Bool=true
        ) where {T<:SignedReal} -> 
    PauliSum{T}

    h * phase -> PauliSum
    phase * h -> PauliSum

Multiply `h` by a phase `phase`, returning a new `PauliSum` in the canonical form. If 
`simplification=true`, the same simplification procedure used by the `PauliSum` constructor 
(when the same-named argument is set to `true`) is applied to the result. The result does 
not reference any data in `h`.

When `T` is specified, phase multiplication and merging use the precision of 
`$(extendType|>repr)(T, Complex{T1})`, where `T1` is the core type of `h`. The resulting 
coefficients are then converted to `Complex{T}`.
"""
function mul(::Type{T}, h::PauliSum{T1}, phase::PhaseFactor, simplification::Bool=true
             ) where {T<:SignedReal, T1<:SignedReal}
    checkCoreDataTypeForPauliSum(T)
    tempC = extendType(T, Complex{T1})
    rotate(c) = applyPhase(accurateConvert(tempC, c), phase)
    if tempC === Complex{T} || proveCanonical(h)
        return PauliSum(rotate, T, h, simplification)
    end
    PauliSum(T, map(PauliStr, h.str), map(rotate, h.coeff), simplification)
end

mul(h::PauliSum{T}, phase::PhaseFactor, simplification::Bool=true) where {T<:SignedReal} = 
mul(T, h, phase, simplification)


Base.:*(op::PauliStrOrSum, num::PhaseOrCoeff) = mul(op, num)
Base.:*(num::PhaseOrCoeff, op::PauliStrOrSum) = mul(op, num)
Base.:*(op1::PauliStrOrSum, op2::PauliStrOrSum) = mul(op1, op2)


"""
    scale!(s::PauliStr, p::PhaseFactor) -> PauliStr

Multiply `s` in place by a phase `p` (absorbed into `s.phase`), returning the mutated `s`.
"""
function scale!(s::PauliStr, p::PhaseFactor)
    newPhase = PhaseFactor((UInt8(s.phase) + UInt8(p)) & 3)
    s.phase = newPhase
    s
end

#> Validate all exact results, including conversion to storage, before the first write.
function mapCoeffs!(f::F, h::PauliSum{T}) where {F, T<:SignedReal}
    T <: AbstractFloat || foreach(x -> Complex{T}(f(x)), h.coeff)
    map!(f, h.coeff)
    h
end


"""
    scale!(h::PauliSum{T}, p::PhaseFactor) where {T<:SignedReal} -> PauliSum{T}

Multiply `h` in place by a phase `p` and return the mutated `h`. The phase is absorbed
into the coefficients of `h`, preserving the stored precision of each `BigFloat` component.
For exact coefficient types, overflow is checked before any coefficient is changed.
"""
function scale!(h::PauliSum{T}, p::PhaseFactor) where {T<:SignedReal}
    p == posRea && (return h)

    #> A fixed phase in each closure lets the compiler vectorize the coefficient loop
    rotate = if p == posImg
        x -> applyPhase(x, posImg)
    elseif p == negRea
        x -> applyPhase(x, negRea)
    else
        x -> applyPhase(x, negImg)
    end

    mapCoeffs!(rotate, h)
end

"""
    scale!(h::PauliSum, c::Union{T, Complex{T}}) where {T<:SignedReal} -> PauliSum

Multiply `h` in place by a coefficient `c`, returning the mutated `h`. `h.coeff` is scaled 
in place, thus each product `h.coeff[i] * c` must be able to be converted to 
`eltype(h.coeff)`. For exact coefficient types (e.g., `Int`), every product is verified 
(via the same overflow checking policy used by the constructor of `PauliSum`) before `h` is 
mutated. For signed integer storage, a finite `Float16`, `Float32` or `Float64` 
multiplier (real or complex) is applied exactly. A fractional product raises an 
`InexactError`. Scaling preserves the stored strings and retains zero coefficients. 
If `h` is in the canonical form, it stays in that form but may no longer be in the 
simplified form. To remove zero-coefficient terms, rebuild the mutated `h` via 
`PauliSum(h, true)`.

For `BigFloat` arithmetic, the precision and exponent rules of [`$(mul|>repr)`](@ref) 
apply. A finite nonzero floating-point input outside the active MPFR exponent range 
raises a `DomainError` before any coefficient is changed.
"""
function scale!(h::PauliSum{T}, c::SRealOrComplex) where {T<:SignedReal}
    if T <: Signed && real(typeof(c)) <: IEEE754Float && isfinite(c)
        m, k = computeDyadicParts(c)
        if m isa Int64 && T <: BitSInteger && sizeof(T) <= sizeof(m)
            #> The low k bits must vanish in every component. Check them together, 
            #> then test both endpoints since real scaling is monotone.
            lo = hi = bits = zero(T)
            for z in h.coeff
                x, y = reim(z)
                bits |= x | y
                lo = min(lo, x, y)
                hi = max(hi, x, y)
            end
            if (bits >> k) << k == bits
                T(widemul(lo >> k, m))
                T(widemul(hi >> k, m))
                #> All products now fit in T, so the second pass needs no widening.
                let a = m
                    map!(z -> complex((real(z) >> k)*a, (imag(z) >> k)*a), h.coeff)
                end
                return h
            end
        end
        return mapCoeffs!(genDyadicMultiplier(T, m, k), h)
    end
    C = promoteCoreType(h, c)
    #> Validate every stored component before the first write.
    checkOperandRange(C, c, h.coeff)
    F = c isa Real ? C : Complex{C}
    factor = C === BigFloat ? prepareOperand(F, c, false) : c
    mapCoeffs!(h) do z
        #> Supply a BigFloat partner so promotion cannot round the BigInt multiplier.
        if T <: IEEE754Float && real(typeof(factor)) === BigInt
            z = prepareOperand(Complex{BigFloat}, z, false)
        end
        adaptMul(z, factor)
    end
end


#> Check if `op1` and `op2` are equal, under the premise that they both are operators with 
#> only finite term coefficients. The equality is determined by whether they are identical 
#> or form equal forms. An exact canonical form is potentially restored via 
#> `toExactCanonicalForm` at the promoted core data type of `op1` and `op2`. If any 
#> operator has at least one non-finite coefficient, the function exits with `missing`, or 
#> throws an `ArgumentError` when `explicitError=true`.
function checkEqualFinitePauliOps(op1::PauliStrOrSum, op2::PauliStrOrSum, 
                                  explicitError::Bool=false)::MissingOr{Bool}
    #> Early exit as soon as one operator has non-finite coefficients
    checkFinitePauliCoeffs(op1, :op1, explicitError) || (return missing)
    checkFinitePauliCoeffs(op2, :op2, explicitError) || (return missing)

    op1 === op2 && (return true)

    #> Both ops are formatted before the check to ensure argument-permutation invariance
    T = promoteCoreType(op1, op2) #> Promoted core data type
    isCan1, op1Local = toExactCanonicalForm(T, op1)
    isCan2, op2Local = toExactCanonicalForm(T, op2)

    isCan1 && isCan2 && op1Local == op2Local
end


"""
    checkCommute(op1::PauliStr, op2::PauliStr, onlyFinite::Bool=true) -> Bool

    checkCommute(op1::PauliStr, op2::PauliSum, onlyFinite::Bool=true) -> Bool

    checkCommute(op1::PauliSum, op2::PauliStr, onlyFinite::Bool=true) -> Bool

    checkCommute(op1::PauliSum, op2::PauliSum, onlyFinite::Bool=true) -> Bool

Return `true` if `op1` and `op2` commute. For two `PauliStr`, `false` also means they 
anticommute. In other cases, no such dichotomy exists. When the two operators 
explicitly act on different numbers of sites, commutation is evaluated under the implicit 
identity-padding convention (see [`PauliStr`](@ref) and [`PauliSum`](@ref)): the sites of 
the longer Pauli string beyond the shorter one's site count act against identities and 
never affect the result.

If `onlyFinite=true` (by default), an `ArgumentError` is thrown when `op1`, `op2`, 
`op1 * op2`, or `op2 * op1` holds a non-finite coefficient (e.g., `Inf` or `NaN`). If 
`onlyFinite=false`, any non-finite coefficient detected leads to `false` being returned.

# Self-commutator
In the cases where both `op1` and `op2` hold no non-finite coefficient, their commutativity 
may be determined without evaluating `op1 * op2` or `op2 * op1`. In particular, as long as 
`op1` and `op2` are identical objects (verified via `Base.:===`) or can form (or reform) 
exact canonical forms that are also equal to each other, `true` is returned. The two forms 
are constructed with the core data type promoted from those of `op1` and `op2`. Moreover, a 
`PauliSum` with mergeable terms cannot be reconstructed in the exact canonical form with a 
non-exact core data type (e.g., `AbstractFloat`); with an exact one (e.g., `Int` or 
`Rational{Int}`), its terms can still be merged, following the overflow checking policy of 
`PauliSum`.
"""
function checkCommute(op1::PauliStr, op2::PauliStr, ::Bool=true)::Bool
    z1, x1 = op1.z, op1.x
    z2, x2 = op2.z, op2.x
    nWord = min(length(z1), length(z2))   #> Shorter string is complemented with identities
    parity = 0
    @inbounds for w in 1:nWord
        parity += count_ones(z1[w] & x2[w]) + count_ones(x1[w] & z2[w])
    end
    iseven(parity)
end


function selectProdSum(selector::F, ::Type{T}, op1::PauliStr, op2::PauliStr
                       ) where {F<:AbstractCallable, T<:SignedReal}
    selector(op1, op2) ? PauliSum(T, (genMemory∘mul)(op1, op2)) : PauliSum(T)
end

function selectProdSum(selector::F, ::Type{T}, op1::PauliStr, op2::PauliSum
                       ) where {F<:AbstractCallable, T<:SignedReal}
    selLocal = (pair::Pair{PauliStr, <:Complex{<:SignedReal}})->selector(op1, pair.first)
    mul(T, op1, PauliSum(selLocal, op2, false))
end

function selectProdSum(selector::F, ::Type{T}, op1::PauliSum, op2::PauliStr
                       ) where {F<:AbstractCallable, T<:SignedReal}
    selLocal = (pair::Pair{PauliStr, <:Complex{<:SignedReal}})->selector(pair.first, op2)
    mul(T, PauliSum(selLocal, op1, false), op2)
end

function selectProdSum(selector::F, ::Type{T}, op1::PauliSum, op2::PauliSum
                       ) where {F<:AbstractCallable, T<:SignedReal}
    strs1 = op1.str
    strs2 = op2.str
    nStr1 = countStrings(op1)
    nStr2 = countStrings(op2)
    coeffs1 = op1.coeff
    coeffs2 = op2.coeff
    
    @inbounds begin
        idxPairs = ((i, j) for j in 1:nStr2 for i in 1:nStr1 
                    if selector(strs1[begin+i-1], strs2[begin+j-1]))
        s = map(idxPairs) do (i, j);      mul(  strs1[begin+i-1],   strs2[begin+j-1]) end
        c = map(idxPairs) do (i, j); adaptMul(coeffs1[begin+i-1], coeffs2[begin+j-1]) end
    end
    PauliSum(T, s, c)
end

function selectProdSum(selector::F, op1::PauliStrOrSum, op2::PauliStrOrSum
                       ) where {F<:AbstractCallable}
    coreT = if (op1 isa PauliStr) && (op2 isa PauliStr)
        getCoreDataType(PauliStr)
    else
        promoteCoreType(op1, op2)
    end
    selectProdSum(selector, coreT, op1, op2)
end


function checkCommute(op1::PauliStrOrSum, op2::PauliStrOrSum, onlyFinite::Bool=true)
    res = checkEqualFinitePauliOps(op1, op2, onlyFinite)
    ismissing(res) ? (return false) : (res && (return true))

    #> Zero operators commute with any operators
    (isExplicitZeroOp(op1) || isExplicitZeroOp(op2)) && (return true)

    op = selectProdSum(checkAntiCom, op1, op2)::PauliSum
    checkFinitePauliCoeffs(op, Symbol("op1 * op2"), onlyFinite) || (return false)
    (iszero∘countStrings)(op)
end


"""
    checkAntiCom(op1::PauliStr, op2::PauliStr, onlyFinite::Bool=true) -> Bool

    checkAntiCom(op1::PauliStr, op2::PauliSum, onlyFinite::Bool=true) -> Bool

    checkAntiCom(op1::PauliSum, op2::PauliStr, onlyFinite::Bool=true) -> Bool

    checkAntiCom(op1::PauliSum, op2::PauliSum, onlyFinite::Bool=true) -> Bool

Return `true` if `op1` and `op2` anticommute; otherwise, return `false`. For two 
`PauliStr`, this function is the logical negation of [`checkCommute`](@ref). In other 
cases, no such dichotomy exists. When the operators explicitly act on different numbers of 
sites, the implicit identity-padding convention applies (see [`PauliStr`](@ref) and 
[`PauliSum`](@ref)).

If `onlyFinite=true` (by default), an `ArgumentError` is thrown when `op1`, `op2`, 
`op1 * op2`, or `op2 * op1` holds a non-finite coefficient (e.g., `Inf` or `NaN`). If 
`onlyFinite=false`, any non-finite coefficient detected leads to `false` being returned.
"""
function checkAntiCom(op1::PauliStr, op2::PauliStr, ::Bool=true)::Bool
    !checkCommute(op1, op2)
end

function checkAntiCom(op1::PauliStrOrSum, op2::PauliStrOrSum, onlyFinite::Bool=true)
    allFinite = true

    for (i, op) in zip((1, 2), (op1, op2))
        allFinite *= checkFinitePauliCoeffs(op, Symbol(:op, i), onlyFinite)
    end
    allFinite || (return false)

    #> Zero operators anticommute with any operators
    (isExplicitZeroOp(op1) || isExplicitZeroOp(op2)) && (return true)

    op = selectProdSum(checkCommute, op1, op2)::PauliSum
    checkFinitePauliCoeffs(op, Symbol("op1 * op2"), onlyFinite) || (return false)
    (iszero∘countStrings)(op)
end


"""
    evalCommute(op1::PauliStr, op2::PauliStr, onlyFinite::Bool=true) -> PauliSum{Int}

    evalCommute(op1::PauliStr, op2::PauliSum{T}, onlyFinite::Bool=true
                ) where {T<:SignedReal} -> 
    PauliSum{T}

    evalCommute(op1::PauliSum{T}, op2::PauliStr, onlyFinite::Bool=true
                ) where {T<:SignedReal} -> 
    PauliSum{T}

    evalCommute(op1::PauliSum{T1}, op2::PauliSum{T2}, onlyFinite::Bool=true
                ) where {T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{$(getCTPromoterStr(:T1, :T2))}

Return the commutator 
``[\\hat{O}_1, \\hat{O}_2] = \\hat{O}_1 \\hat{O}_2 - \\hat{O}_2 \\hat{O}_1``, with 
``\\hat{O}_1`` and ``\\hat{O}_2`` denoting `op1` and `op2` respectively, as a `PauliSum`. 
The multiplications within the commutation follow the implicit identity-padding convention 
of [`$(mul|>repr)`](@ref), so when the two operators explicitly act on different numbers of 
sites, the returned sum explicitly acts on the larger site count. When the commutator is 
zero (i.e., when `op1` and `op2` commute), this function returns an empty `PauliSum` as the 
zero operator.

If `onlyFinite=true` (by default), an `ArgumentError` is thrown when `op1`, `op2`, 
`op1 * op2`, or `op2 * op1` holds a non-finite coefficient (e.g., `Inf` or `NaN`). Whenever 
a commutator is returned under this setting, it is the zero operator if and only if 
[`checkCommute(op1, op2, true)`](@ref `checkCommute`) also returns `true`. 
If `onlyFinite=false`, the commutator is evaluated without these validations, in which case 
non-finite coefficients propagate through the floating-point arithmetic (e.g., `Inf - Inf` 
leaves a term with a `NaN` coefficient), and the result may not be consistent with 
`checkCommute`. In either case, the coefficients of the returned commutator are still 
subject to overflow or floating-point arithmetic errors. `onlyFinite` has no effect in 
method `evalCommute(::PauliStr, ::PauliStr, onlyFinite::Bool)`.

# Self-commutator
In the cases where both `op1` and `op2` hold no non-finite coefficient, their commutativity 
may be determined without evaluating `op1 * op2` or `op2 * op1`. In particular, as long as 
`op1` and `op2` are identical objects (verified via `Base.:===`) or can form (or reform) 
exact canonical forms that are also equal to each other, a zero-term `PauliSum` is 
returned. The two forms are constructed with the core data type promoted from those of 
`op1` and `op2`. Moreover, a `PauliSum` with mergeable terms cannot be reconstructed in the 
exact canonical form with a non-exact core data type (e.g., `AbstractFloat`); with an exact 
one (e.g., `Int` or `Rational{Int}`), its terms can still be merged, following the overflow 
checking policy of `PauliSum`.
"""
function evalCommute(op1::PauliStr, op2::PauliStr, ::Bool=true)
    prod1 = mul(op1, op2)
    prod2 = mul(op2, op1)
    coreT = getCoreDataType(PauliStr)
    prod1 == prod2 ? PauliSum(coreT) : PauliSum(coreT, [prod1, scale!(prod2, negRea)])
end

function evalCommute(op1::PauliStrOrSum, op2::PauliStrOrSum, onlyFinite::Bool=true)
    if isequal(checkEqualFinitePauliOps(op1, op2, onlyFinite), true)
        return PauliSum(promoteCoreType(op1, op2))
    end

    op = selectProdSum(checkAntiCom, op1, op2)::PauliSum
    checkFinitePauliCoeffs(op, Symbol("op1 * op2"), onlyFinite) || (return false)
    scale!(op, eltype(op.coeff)(2))
    op
end


"""
    evalAntiCom(op1::PauliStr, op2::PauliStr, onlyFinite::Bool=true) -> PauliSum{Int}

    evalAntiCom(op1::PauliStr, op2::PauliSum{T}, onlyFinite::Bool=true
                ) where {T<:SignedReal} -> 
    PauliSum{T}

    evalAntiCom(op1::PauliSum{T}, op2::PauliStr, onlyFinite::Bool=true
                ) where {T<:SignedReal} -> 
    PauliSum{T}

    evalAntiCom(op1::PauliSum{T1}, op2::PauliSum{T2}, onlyFinite::Bool=true
                ) where {T1<:SignedReal, T2<:SignedReal} -> 
    PauliSum{$(getCTPromoterStr(:T1, :T2))}

Return the anticommutator 
``\\{\\hat{O}_1, \\hat{O}_2\\} = \\hat{O}_1 \\hat{O}_2 + \\hat{O}_2 \\hat{O}_1``, with 
``\\hat{O}_1`` and ``\\hat{O}_2`` denoting `op1` and `op2` respectively, as a `PauliSum`. 
The multiplications within the anticommutation follow the implicit identity-padding 
convention of [`$(mul|>repr)`](@ref), so when the two operators explicitly act on different 
numbers of sites, the returned sum explicitly acts on the larger site count. When the 
anticommutator is zero (i.e., when `op1` and `op2` anticommute), this function returns an 
empty `PauliSum` as the zero operator.

If `onlyFinite=true` (by default), an `ArgumentError` is thrown when `op1`, `op2`, 
`op1 * op2`, or `op2 * op1` holds a non-finite coefficient (e.g., `Inf` or `NaN`). Whenever 
an anticommutator is returned under this setting, it is the zero operator if and only if 
[`checkAntiCom(op1, op2, true)`](@ref `checkAntiCom`) also returns `true`. 
If `onlyFinite=false`, the anticommutator is evaluated without these validations, in which 
case non-finite coefficients propagate through the floating-point arithmetic (e.g., 
`Inf - Inf` leaves a term with a `NaN` coefficient), and the result may not be consistent 
with `checkAntiCom`. In either case, the coefficients of the returned anticommutator are 
still subject to overflow or floating-point arithmetic errors. `onlyFinite` has no effect 
in method `evalAntiCom(::PauliStr, ::PauliStr, onlyFinite::Bool)`.
"""
function evalAntiCom(op1::PauliStr, op2::PauliStr, ::Bool=true)
    prod1 = mul(op1, op2)
    prod2 = mul(op2, op1)
    coreT = getCoreDataType(PauliStr)
    prod1 == prod2 ? PauliSum(coreT, [prod1, prod2]) : PauliSum(coreT)
end

function evalAntiCom(op1::PauliStrOrSum, op2::PauliStrOrSum, onlyFinite::Bool=true)
    if onlyFinite
        for (i, op) in zip((1, 2), (op1, op2))
            checkFinitePauliCoeffs(op, Symbol(:op, i))
        end
    end

    op = selectProdSum(checkCommute, op1, op2)::PauliSum
    checkFinitePauliCoeffs(op, Symbol("op1 * op2"), onlyFinite) || (return false)
    scale!(op, eltype(op.coeff)(2))
    op
end


#> At a floating-point promotion, preserve each operand's stored precision.
function formatAdjointOperand(::Type{T}, op::PauliStrOrSum) where {T<:SignedReal}
    if !(T <: AbstractFloat) || op isa PauliStr
        return toExactCanonicalForm(T, op, true)
    end
    S = real(eltype(op.coeff))
    S <: AbstractFloat && (return toExactCanonicalForm(op, true))
    if proveCanonical(op)
        h = any(iszero, op.coeff) ? PauliSum(p->!iszero(p.second), op, false) : op
        return true => h
    end

    #> Reject duplicates after padding, before any addition. Widen an exact component 
    #> if necessary so that absorbing a phase can negate its most negative value.
    strs = sanitize(op.str)
    if !allEqualSiteCounts(strs)
        n = countSites(op)
        strs = map(s -> PauliStr(s, n), strs)
    end
    allUniquePauliBits(strs) || (return false => op)
    W = S <: Union{BitSInteger, Rational{<:BitSInteger}} ? widen(S) : S
    true => PauliSum(W, strs, op.coeff)
end


"""
    checkAdjoint(op1::PauliStr, op2::PauliStr) -> Bool

    checkAdjoint(op1::PauliStr, op2::PauliSum) -> Bool

    checkAdjoint(op1::PauliSum, op2::PauliStr) -> Bool

    checkAdjoint(op1::PauliSum, op2::PauliSum) -> Bool

Return `true` if `op1` and `op2` are the Hermitian adjoints of each other. The judgment is 
exact, so two operators that are the adjoints of each other in exact arithmetic can fail 
the test if their coefficients carry floating-point rounding residues. When `op1` and 
`op2` are identical objects (verified via `Base.:===`), this function falls back to 
`isHermitian(op1)` (see [`isHermitian`](@ref)).

Unlike [`checkCommute`](@ref), this function does not follow the implicit identity-padding 
convention (see [`PauliStr`](@ref) and [`PauliSum`](@ref)). Unless both of them are zero 
operators, `op1` and `op2` explicitly acting on different numbers of sites (indicated by 
[`countSites`](@ref)) are not considered the adjoints of each other.

# Verification of mergeable terms
Canonical terms are compared at their stored precisions. The promoted core type determines 
whether merging is exact. When `op1` and `op2` are distinct and either has mergeable 
terms, the function returns `false` for a non-exact type (e.g., `AbstractFloat`) to avoid 
potential false positives resulting from rounding errors during the merging. To have such 
an operator verified with its terms merged, canonicalize it first (e.g., via 
`PauliSum(op1)`). For an exact promoted core data type (e.g., `Int` or `Rational{Int}`), 
the terms are merged at that type for the verification, following the overflow checking 
policy of `PauliSum`.
"""
function checkAdjoint(op1::PauliStr, op2::PauliStr)::Bool
    #> Two phase factors are the complex conjugates of each other iff their product is 1
    isequal(mul(op1.phase, op2.phase), posRea) && 
    isequal(op1.n, op2.n) && 
    isequal(op1.x, op2.x) && 
    isequal(op1.z, op2.z)
end

function checkAdjoint(op1::PauliStrOrSum, op2::PauliStrOrSum)
    op1 === op2 && (return isHermitian(op1))

    T = promoteCoreType(op1, op2) #> Promoted core data type
    isCan1, op1Local = formatAdjointOperand(T, op1)
    isCan2, op2Local = formatAdjointOperand(T, op2)
    (isCan1 && isCan2) || (return false)

    op1Local.str == op2Local.str || (return false) #> Strings are phase-less
    all(zip(op1Local.coeff, op2Local.coeff)) do (coeff1, coeff2)
        checkConj(coeff1, coeff2) #> Comparison without performing complex conjugation
    end
end


"""
    toAdjoint(str::PauliStr) -> PauliStr

    str' -> PauliStr

Return the Hermitian adjoint (namely the Hermitian conjugate) of `str`. The returned string 
carries the same single-site Pauli operators as `str` with the phase conjugated and does 
not reference any data in `str`.
"""
function toAdjoint(str::PauliStr)
    phaseConj = PhaseFactor((0x4 - UInt8(str.phase)) & 0x3) #> conj(im^k) == im^(4-k mod 4)
    PauliStr(str, str.n, phaseConj)
end

"""
    toAdjoint(h::PauliSum{T}, simplification::Bool=true) where {T<:SignedReal} -> 
    PauliSum{T}

    h' -> PauliSum

Return the Hermitian adjoint of `h` in the canonical form. The result does not reference 
any data in `h`. Coefficient conjugation follows the overflow checking policy of 
[`PauliSum`](@ref). With `simplification=true`, terms with zero coefficients are dropped. 
The expression `h'` is equivalent to `toAdjoint(h)`.

For a fixed-width signed integer type `S`, conjugation throws an `OverflowError` if 
`T === S` and a stored imaginary part equals `typemin(S)`, or if `T === Rational{S}` and 
the numerator of a stored imaginary part equals `typemin(S)`.

# Comparison with the adjoint
Suppose [`isCanonical(h, true)`](@ref `isCanonical`) returns `true`, so that `h` is in the 
simplified form and is sanitized. If the conjugate of every stored coefficient is 
representable in `Complex{T}`, `h == h'` is equivalent to 
[`isHermitian(h)`](@ref `isHermitian`). If, in addition, no coefficient contains a NaN, the 
adjoint is an involution under `==`, i.e., `(h')' == h`.

# Examples
```jldoctest
julia> h = PauliSum([pauli"XXIXX", pauli"XXIYX"], [1, im]);

julia> (h')' == h
true
```
"""
function toAdjoint(h::PauliSum, simplification::Bool=true)
    hStrs = h.str
    #> Strings with phase `posRea` are self-adjoint and need no `toAdjoint` which allocates
    strs = all(str->isequal(posRea, str.phase), hStrs) ? hStrs : map(toAdjoint, hStrs)
    PauliSum(strs, map(adaptConj, h.coeff), simplification)
end

Base.adjoint(op::PauliStrOrSum) = toAdjoint(op)
