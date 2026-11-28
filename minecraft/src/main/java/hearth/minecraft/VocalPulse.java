package hearth.minecraft;

import net.minecraft.network.RegistryByteBuf;
import net.minecraft.network.codec.PacketCodec;
import net.minecraft.network.packet.CustomPayload;
import net.minecraft.util.Identifier;

/** One fragment of the pressure-band drives issued to the learner avatar's mouth. */
public record VocalPulse(long sequence, int offset, int total, byte[] bands) implements CustomPayload {
    static final int BANDS = 257;
    static final int MIN_FRAMES = 24;
    static final int MAX_FRAMES = 480;
    static final int FRAGMENT = 96 * BANDS;
    static final Id<VocalPulse> ID = new Id<>(Identifier.of("hearth", "vocal_pulse"));
    static final PacketCodec<RegistryByteBuf, VocalPulse> CODEC = new PacketCodec<>() {
        @Override
        public void encode(RegistryByteBuf buffer, VocalPulse pulse) {
            buffer.writeLong(pulse.sequence());
            buffer.writeVarInt(pulse.offset());
            buffer.writeVarInt(pulse.total());
            buffer.writeByteArray(pulse.bands());
        }

        @Override
        public VocalPulse decode(RegistryByteBuf buffer) {
            return new VocalPulse(buffer.readLong(), buffer.readVarInt(), buffer.readVarInt(),
                buffer.readByteArray(FRAGMENT));
        }
    };

    @Override
    public Id<? extends CustomPayload> getId() {
        return ID;
    }

    boolean fitsBody() {
        return sequence >= 0 && effortSize(total) && offset >= 0 && offset < total
            && offset % FRAGMENT == 0 && bands.length == Math.min(FRAGMENT, total - offset);
    }

    static boolean effortSize(int size) {
        return size >= MIN_FRAMES * BANDS && size <= MAX_FRAMES * BANDS && size % BANDS == 0;
    }
}
