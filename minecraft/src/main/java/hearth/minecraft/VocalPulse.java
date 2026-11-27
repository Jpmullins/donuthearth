package hearth.minecraft;

import net.minecraft.network.RegistryByteBuf;
import net.minecraft.network.codec.PacketCodec;
import net.minecraft.network.packet.CustomPayload;
import net.minecraft.util.Identifier;

/** Relative pressure-band drives issued to the learner avatar's mouth. */
public record VocalPulse(long sequence, byte[] bands) implements CustomPayload {
    static final int BANDS = 257;
    static final int MAX_FRAMES = 96;
    static final Id<VocalPulse> ID = new Id<>(Identifier.of("hearth", "vocal_pulse"));
    static final PacketCodec<RegistryByteBuf, VocalPulse> CODEC = new PacketCodec<>() {
        @Override
        public void encode(RegistryByteBuf buffer, VocalPulse pulse) {
            buffer.writeLong(pulse.sequence());
            buffer.writeByteArray(pulse.bands());
        }

        @Override
        public VocalPulse decode(RegistryByteBuf buffer) {
            return new VocalPulse(buffer.readLong(), buffer.readByteArray(BANDS * MAX_FRAMES));
        }
    };

    @Override
    public Id<? extends CustomPayload> getId() {
        return ID;
    }

    boolean fitsBody() {
        return sequence >= 0 && bands.length % BANDS == 0
            && bands.length >= 24 * BANDS && bands.length <= MAX_FRAMES * BANDS;
    }
}
