# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import enum
from dataclasses import dataclass
from typing import Sequence

from cuda.tile._bytecode import encodings
from cuda.tile._bytecode.basic import (
    StringTable,
    TaggedAttribute,
    UntaggedAttribute,
    encode_signed_varint,
    encode_varint,
)
from cuda.tile._bytecode.type import TypeId, encode_typeid


class _AttributeTag(enum.Enum):
    SymbolicExprInt = 0xD1
    SymbolicTuple = 0xD8
    Layout = 0xD9
    ConcreteType = 0xDB
    Access = 0xDF
    ScratchRequest = 0xE0
    SymbolicExprConstStr = 0xE4


@dataclass(frozen=True)
class SymbolicExprInt(TaggedAttribute):
    value: int

    def encode_tagged(self, string_table: StringTable, buf: bytearray):
        encode_varint(_AttributeTag.SymbolicExprInt.value, buf)
        encode_signed_varint(self.value, buf)


@dataclass(frozen=True)
class ConcreteType(TaggedAttribute):
    type_id: TypeId

    def encode_tagged(self, string_table: StringTable, buf: bytearray):
        encode_varint(_AttributeTag.ConcreteType.value, buf)
        encode_typeid(self.type_id, buf)


@dataclass(frozen=True)
class SymbolicExprConstStr(TaggedAttribute):
    value: str

    def encode_tagged(self, string_table: StringTable, buf: bytearray):
        encode_varint(_AttributeTag.SymbolicExprConstStr.value, buf)
        encode_varint(string_table[self.value.encode()].string_id, buf)


@dataclass(frozen=True)
class SymbolicTuple(TaggedAttribute):
    values: Sequence[TaggedAttribute]

    def encode_untagged(self, string_table: StringTable, buf: bytearray):
        encode_varint(len(self.values), buf)
        for v in self.values:
            v.encode_tagged(string_table, buf)

    def encode_tagged(self, string_table: StringTable, buf: bytearray):
        encode_varint(_AttributeTag.SymbolicTuple.value, buf)
        self.encode_untagged(string_table, buf)


@dataclass(frozen=True)
class Layout(TaggedAttribute):
    shapes: SymbolicTuple
    strides: SymbolicTuple

    def encode_tagged(self, string_table: StringTable, buf: bytearray):
        encode_varint(_AttributeTag.Layout.value, buf)
        self.shapes.encode_untagged(string_table, buf)
        self.strides.encode_untagged(string_table, buf)


@dataclass(frozen=True)
class ScratchRequest(TaggedAttribute, UntaggedAttribute):
    size: TaggedAttribute
    alignment: TaggedAttribute

    def encode_untagged(self, string_table: StringTable, buf: bytearray):
        self.size.encode_tagged(string_table, buf)
        self.alignment.encode_tagged(string_table, buf)

    def encode_tagged(self, string_table: StringTable, buf: bytearray):
        encode_varint(_AttributeTag.ScratchRequest.value, buf)
        self.encode_untagged(string_table, buf)


@dataclass(frozen=True)
class Access(TaggedAttribute):
    value: encodings.Access

    def encode_tagged(self, string_table: StringTable, buf: bytearray):
        encode_varint(_AttributeTag.Access.value, buf)
        buf.extend(self.value._value_)


@dataclass(frozen=True)
class MemorySpace(UntaggedAttribute):
    value: encodings.MemorySpace

    def encode_untagged(self, string_table: StringTable, buf: bytearray):
        buf.extend(self.value._value_)
